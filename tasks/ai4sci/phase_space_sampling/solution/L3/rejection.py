from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch

from physics import physical_features


class TwoStageScorer:
    def __init__(self, scorer):
        self.scorer = scorer
        self.device = scorer.device
        self.batch = scorer.model_batch
        self.feature_graph = None
        self.neural_graph = None
        if scorer.options.get('cuda_graph', False) and self.device.type == 'cuda':
            self.initialize_graphs()

    def prepare(self, coords):
        features, offset, valid = physical_features(coords, **self.scorer.physics)
        return features.to(torch.float32), offset, valid

    @torch.no_grad()
    def initialize_graphs(self):
        with torch.cuda.device(self.device):
            self.coords_input = torch.zeros((self.batch, 16), dtype=torch.float64, device=self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for repeat in range(3):
                    self.prepare(self.coords_input)
            stream.synchronize()
            self.feature_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.feature_graph, stream=stream):
                self.feature_outputs = self.prepare(self.coords_input)
            self.features_input = torch.zeros_like(self.feature_outputs[0])
            self.offset_input = torch.zeros_like(self.feature_outputs[1])
            self.valid_input = torch.zeros_like(self.feature_outputs[2])
            self.helicity_input = torch.zeros(self.batch, dtype=torch.long, device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for repeat in range(3):
                    self.scorer.predict_features(self.features_input, self.offset_input,
                                                 self.valid_input, self.helicity_input)
            stream.synchronize()
            self.neural_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.neural_graph, stream=stream):
                self.neural_outputs = self.scorer.predict_features(self.features_input, self.offset_input,
                                                                   self.valid_input, self.helicity_input)
            torch.cuda.current_stream(self.device).wait_stream(stream)

    @torch.no_grad()
    def features(self, coords):
        if self.feature_graph is None:
            return self.prepare(coords)
        outputs = [[], [], []]
        for start in range(0, len(coords), self.batch):
            count = min(self.batch, len(coords) - start)
            self.coords_input[:count].copy_(coords[start:start + count])
            if count < self.batch:
                self.coords_input[count:].zero_()
            self.feature_graph.replay()
            for destination, source in zip(outputs, self.feature_outputs):
                destination.append(source[:count].clone())
        return tuple(torch.cat(chunks) for chunks in outputs)

    @torch.no_grad()
    def predict(self, features, offset, valid, helicity):
        outputs = []
        for start in range(0, len(features), self.batch):
            end = min(start + self.batch, len(features))
            if self.neural_graph is None:
                outputs.append(self.scorer.predict_features(features[start:end], offset[start:end],
                                                             valid[start:end], helicity[start:end]))
                continue
            count = end - start
            for destination, source in [(self.features_input, features), (self.offset_input, offset),
                                        (self.valid_input, valid), (self.helicity_input, helicity)]:
                destination[:count].copy_(source[start:end])
                if count < self.batch:
                    destination[count:].zero_()
            self.neural_graph.replay()
            outputs.append(self.neural_outputs[:count].clone())
        return torch.cat(outputs)


class RejectionSampler:
    """Bounded surrogate rejection with a saved, stratified estimate of Z.

    The first event chooses the block helicity by joint rejection. The other
    events are independent conditional rejections for that helicity. Every
    event consequently has marginal p(h) q_vegas(y) s(y,h) / Z, without needing
    separately estimated helicity normalizations.
    """

    def __init__(self, scorer, log_normalizer):
        self.scorer = scorer
        self.device = scorer.device
        self.models = scorer.models
        self.options = scorer.options
        self.log_normalizer = float(log_normalizer)
        if not math.isfinite(self.log_normalizer):
            raise ValueError('rejection normalization must be finite')
        self.block_batch = int(self.options['rejection_block_batch'])
        self.candidates_per_block = int(self.options['rejection_candidates_per_block'])
        self.joint_batch = int(self.options['rejection_joint_batch'])
        if min(self.block_batch, self.candidates_per_block, self.joint_batch) < 1:
            raise ValueError('rejection batch sizes must be positive')
        self.two_stage = None
        if self.options.get('two_stage', False):
            if self.options.get('residual_ceiling') is None:
                raise ValueError('two-stage rejection requires a residual ceiling')
            self.two_stage = TwoStageScorer(scorer)

    @torch.no_grad()
    def propose(self, helicity, generator):
        uniforms = torch.rand((len(helicity), 16), dtype=torch.float64, device=self.device, generator=generator)
        coords, log_base = self.scorer.mapping.forward(uniforms)
        acceptance = torch.rand(len(helicity), dtype=torch.float64, device=self.device, generator=generator)
        log_acceptance = acceptance.log()
        if self.two_stage is None:
            score = self.scorer.log_score(coords, helicity, log_base)
            accepted = log_acceptance < score - self.scorer.log_cap
            density = log_base + self.scorer.log_hel_prob[helicity] + score - self.log_normalizer
            return coords, density, accepted
        features, offset, valid = self.two_stage.features(coords)
        minimum, maximum = float(self.options['log_value_min']), float(self.options['log_value_max'])
        upper_value = offset + float(self.options['residual_ceiling']) + float(self.options['rejection_upper_padding'])
        upper_value = torch.nan_to_num(upper_value, nan=minimum, posinf=maximum, neginf=minimum)
        upper_value = torch.where(valid, upper_value.clamp(min=minimum, max=maximum), minimum)
        upper_score = self.scorer.value_to_log_score(upper_value, helicity, log_base)
        survivors = torch.where(log_acceptance < upper_score - self.scorer.log_cap)[0]
        accepted = torch.zeros(len(helicity), dtype=torch.bool, device=self.device)
        density = torch.zeros_like(log_base)
        if len(survivors):
            values = self.two_stage.predict(features[survivors], offset[survivors], valid[survivors], helicity[survivors])
            score = self.scorer.value_to_log_score(values, helicity[survivors], log_base[survivors])
            accepted[survivors] = log_acceptance[survivors] < score - self.scorer.log_cap
            density[survivors] = (log_base[survivors] + self.scorer.log_hel_prob[helicity[survivors]] +
                                   score - self.log_normalizer)
        return coords, density, accepted

    @torch.no_grad()
    def choose_helicity(self, n_blocks, generator):
        coordinate_chunks, helicity_chunks, density_chunks = [], [], []
        remaining = n_blocks
        expected_trials = math.exp(self.scorer.log_cap - self.log_normalizer)
        while remaining:
            count = min(self.joint_batch, max(self.scorer.model_batch, math.ceil(remaining * expected_trials)))
            helicity = torch.multinomial(self.scorer.hel_prob, count, replacement=True, generator=generator)
            coords, density, accepted = self.propose(helicity, generator)
            indices = torch.where(accepted)[0][:remaining]
            if len(indices):
                coordinate_chunks.append(coords[indices])
                helicity_chunks.append(helicity[indices])
                density_chunks.append(density[indices])
                remaining -= len(indices)
        return torch.cat(coordinate_chunks), torch.cat(helicity_chunks), torch.cat(density_chunks)

    @torch.no_grad()
    def sample(self, n_blocks, seed):
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed) & ((1 << 64) - 1))
        first_coords, helicity, first_density = self.choose_helicity(n_blocks, generator)
        coords = torch.empty((n_blocks, 32, 16), dtype=torch.float64, device=self.device)
        density = torch.empty((n_blocks, 32), dtype=torch.float64, device=self.device)
        coords[:, 0] = first_coords
        density[:, 0] = first_density
        for start in range(0, n_blocks, self.block_batch):
            count = min(self.block_batch, n_blocks - start)
            rows = torch.arange(start, start + count, device=self.device)
            completed = torch.ones(count, dtype=torch.long, device=self.device)
            while len(rows):
                candidate_helicity = helicity[rows].repeat_interleave(self.candidates_per_block)
                proposed_coords, proposed_density, accepted = self.propose(candidate_helicity, generator)
                accepted = accepted.reshape(len(rows), self.candidates_per_block)
                ranks = accepted.cumsum(dim=1)
                remaining = 32 - completed
                selected = accepted & (ranks <= remaining[:, None])
                source_rows, source_columns = torch.where(selected)
                target_columns = completed[source_rows] + ranks[source_rows, source_columns] - 1
                candidate_indices = source_rows * self.candidates_per_block + source_columns
                coords[rows[source_rows], target_columns] = proposed_coords[candidate_indices]
                density[rows[source_rows], target_columns] = proposed_density[candidate_indices]
                completed = completed + torch.minimum(accepted.sum(dim=1), remaining)
                unfinished = completed < 32
                rows = rows[unfinished]
                completed = completed[unfinished]
        return coords.reshape(-1, 16).cpu().numpy(), helicity.cpu().numpy(), density.reshape(-1).cpu().numpy()

    @torch.no_grad()
    def log_prob(self, coords, helicity):
        if not isinstance(coords, torch.Tensor):
            coords = np.ascontiguousarray(coords, dtype=np.float64)
        if not isinstance(helicity, torch.Tensor):
            helicity = np.ascontiguousarray(helicity, dtype=np.int64)
        coords = torch.as_tensor(coords, dtype=torch.float64, device=self.device)
        helicity = torch.as_tensor(helicity, dtype=torch.long, device=self.device)
        if not len(coords):
            return np.empty(0, dtype=np.float64)
        _, log_base = self.scorer.mapping.inverse(coords)
        score = self.scorer.log_score(coords, helicity, log_base)
        return (log_base + self.scorer.log_hel_prob[helicity] + score - self.log_normalizer).cpu().numpy()


@torch.no_grad()
def normalization_worker(scorer, helicities, replicates, seed):
    with torch.cuda.device(scorer.device) if scorer.device.type == 'cuda' else nullcontext():
        generator = torch.Generator(device=scorer.device).manual_seed(int(seed) & ((1 << 64) - 1))
        helicity = torch.as_tensor(helicities, device=scorer.device, dtype=torch.long).repeat_interleave(replicates)
        values = []
        for start in range(0, len(helicity), scorer.orbit_batch):
            hel = helicity[start:start + scorer.orbit_batch]
            base = torch.rand((len(hel), 16), device=scorer.device, dtype=torch.float64, generator=generator)
            _, _, log_scores = scorer.orbit(base, hel)
            values.append(log_scores.exp().mean(dim=1))
        return torch.cat(values).reshape(-1, replicates).cpu().numpy()


def estimate_normalizer(scorers, replicates, seed):
    replicates = int(replicates)
    if replicates < 1:
        raise ValueError('normalization replicates must be positive')
    helicities = np.array_split(np.arange(256), len(scorers))
    unsigned_seed = int(seed) & ((1 << 64) - 1)
    with ThreadPoolExecutor(max_workers=len(scorers)) as executor:
        futures = []
        for index, (scorer, hel) in enumerate(zip(scorers, helicities)):
            sequence = np.random.SeedSequence([unsigned_seed & 0xffffffff, unsigned_seed >> 32, index])
            local_seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
            futures.append(executor.submit(normalization_worker, scorer, hel, replicates, local_seed))
        values = np.concatenate([future.result() for future in futures])
    probabilities = scorers[0].hel_prob.cpu().numpy()
    means = values.mean(axis=1)
    normalizer = float(probabilities @ means)
    standard_error = (float(np.sqrt(np.sum(probabilities ** 2 * values.var(axis=1, ddof=1) / replicates)))
                      if replicates > 1 else None)
    if not math.isfinite(normalizer) or normalizer <= 0:
        raise RuntimeError('invalid surrogate normalization estimate')
    return {'log_normalizer': math.log(normalizer), 'normalizer': normalizer, 'standard_error': standard_error,
            'replicates_per_helicity': replicates, 'orbit_size': scorers[0].orbit_size,
            'events': int(values.size * scorers[0].orbit_size), 'seed': unsigned_seed,
            'helicity_means': means.tolist()}
