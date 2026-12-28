from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from physics import physical_features


class VegasMap:
    def __init__(self, edges, device):
        self.device = torch.device(device)
        self.edges = torch.as_tensor(edges, dtype=torch.float64, device=self.device).contiguous()
        self.widths = self.edges[:, 1:] - self.edges[:, :-1]
        self.bins = self.widths.shape[1]
        self.dimensions = torch.arange(16, device=self.device)
        self.active_dimensions = self.dimensions[self.dimensions != 2]

    def forward(self, uniforms):
        scaled = uniforms * self.bins
        cells = scaled.to(torch.long).clamp(min=0, max=self.bins - 1)
        widths = self.widths[self.dimensions, cells]
        coords = self.edges[self.dimensions, cells] + (scaled - cells) * widths
        coords[:, 2] = uniforms[:, 2]
        log_density = -(self.bins * widths[:, self.active_dimensions]).log().sum(dim=1)
        return coords, log_density

    def inverse(self, coords):
        cells = torch.searchsorted(self.edges, coords.t().contiguous(), right=True).t() - 1
        cells = cells.clamp(min=0, max=self.bins - 1)
        widths = self.widths[self.dimensions, cells]
        uniforms = (cells + (coords - self.edges[self.dimensions, cells]) / widths) / self.bins
        uniforms[:, 2] = coords[:, 2]
        log_density = -(self.bins * widths[:, self.active_dimensions]).log().sum(dim=1)
        return uniforms.clamp(min=0, max=1 - 2 ** -53), log_density


class CosetSampler:
    """Exactly normalized resampling on independent, digitally shifted cosets.

    In VEGAS coordinates u, each helicity has a positive score s(u, h).
    The first K Sobol points form a finite XOR group G, giving the density
    p(h) q_vegas(y) s(u, h) / mean_{v in G} s(u XOR v, h).
    Each block has its own independent uniform coset shift. Conditional on
    its helicity, its 32 categorical selections have this single-event
    marginal. Global azimuth is independently refreshed for each selection.
    No estimated normalization constant or matrix element is used at inference.
    """

    def __init__(self, models, edges, hel_prob, config, device='cuda:0', orbit_size=None, orbit_batch=None,
                 model_dtype='float32', cuda_graph=False):
        self.device = torch.device(device)
        self.config = config
        self.physics = config['physics']
        self.options = config['sample']
        dtype = {'float32': torch.float32, 'float16': torch.float16, 'bfloat16': torch.bfloat16}[model_dtype]
        self.models = [model.to(device=self.device, dtype=dtype).eval() for model in models]
        for model in self.models:
            model.output.float()
        weights = self.options.get('model_weights')
        if weights is None:
            weights = [1.] * len(self.models)
        self.model_weights = torch.as_tensor(weights, dtype=torch.float64, device=self.device)
        if (self.model_weights.shape != (len(self.models),) or not bool(torch.isfinite(self.model_weights).all()) or
                not bool((self.model_weights >= 0).all()) or not bool(self.model_weights.sum() > 0)):
            raise ValueError('model_weights must be nonnegative and match the ensemble')
        self.model_weights = self.model_weights / self.model_weights.sum()
        self.log_model_weights = self.model_weights.log()
        self.mapping = VegasMap(edges, self.device)
        self.hel_prob = torch.as_tensor(hel_prob, dtype=torch.float64, device=self.device)
        self.hel_prob = self.hel_prob / self.hel_prob.sum()
        self.log_hel_prob = self.hel_prob.log()
        sizes = self.options.get('orbit_size_by_models') or {}
        default_size = sizes.get(len(self.models), sizes.get(str(len(self.models)), self.options['orbit_size']))
        self.orbit_size = int(orbit_size or default_size)
        exponent = int(math.log2(self.orbit_size))
        if 2 ** exponent != self.orbit_size:
            raise ValueError('orbit_size must be a power of two')
        engine = torch.quasirandom.SobolEngine(15, scramble=False)
        points = engine.draw_base2(exponent, dtype=torch.float64)
        self.digit_scale = 2 ** int(self.options['digital_bits'])
        if not exponent <= int(self.options['digital_bits']) <= 30:
            raise ValueError('digital_bits must lie between log2(orbit_size) and 30')
        table = torch.zeros((self.orbit_size, 16), dtype=torch.long)
        dimensions = [dimension for dimension in range(16) if dimension != 2]
        table[:, dimensions] = (points * self.digit_scale).to(torch.long)
        self.table = table.to(self.device)
        self.model_batch = int(self.options['model_batch'])
        self.orbit_batch = int(orbit_batch or self.options['orbit_batch'])
        self.floor = float(self.options['density_floor'])
        self.scale = float(self.options['density_scale'])
        self.log_floor = math.log(self.floor)
        self.log_cap = math.log(float(self.options['score_cap']))
        self.graph = None
        if cuda_graph:
            self.initialize_graph()

    @torch.no_grad()
    def initialize_graph(self):
        with torch.cuda.device(self.device):
            self.graph_coords = torch.zeros((self.model_batch, 16), dtype=torch.float64, device=self.device)
            self.graph_helicity = torch.zeros(self.model_batch, dtype=torch.long, device=self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for repeat in range(3):
                    self.log_value_eager(self.graph_coords, self.graph_helicity)
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.graph_values = self.log_value_eager(self.graph_coords, self.graph_helicity)
            torch.cuda.current_stream(self.device).wait_stream(stream)

    @torch.no_grad()
    def log_value(self, coords, helicity):
        if self.graph is None:
            return self.log_value_eager(coords, helicity)
        outputs = []
        for start in range(0, len(coords), self.model_batch):
            count = min(self.model_batch, len(coords) - start)
            self.graph_coords[:count].copy_(coords[start:start + count])
            self.graph_helicity[:count].copy_(helicity[start:start + count])
            if count < self.model_batch:
                self.graph_coords[count:].zero_()
                self.graph_helicity[count:].zero_()
            self.graph.replay()
            outputs.append(self.graph_values[:count].clone())
        return torch.cat(outputs)

    @torch.no_grad()
    def log_value_eager(self, coords, helicity):
        outputs = []
        for start in range(0, len(coords), self.model_batch):
            chunk = coords[start:start + self.model_batch]
            features, offset, valid = physical_features(chunk, **self.physics)
            hel = helicity[start:start + self.model_batch]
            outputs.append(self.predict_features(features, offset, valid, hel))
        return torch.cat(outputs)

    @torch.no_grad()
    def predict_features(self, features, offset, valid, helicity):
        model_features = features.to(torch.float32).masked_fill(~valid[:, None], 0)
        count = len(features)
        if self.options['pad_model_batches'] and count < self.model_batch:
            model_features = torch.nn.functional.pad(model_features, (0, 0, 0, self.model_batch - count))
            helicity = torch.nn.functional.pad(helicity, (0, self.model_batch - count))
        predictions = torch.stack([model(model_features, helicity)[:count].to(torch.float64)
                                   for model in self.models], dim=1)
        value = torch.logsumexp(predictions + self.log_model_weights, dim=1) + offset
        spread = float(self.options['ensemble_spread'])
        if spread:
            center = (predictions * self.model_weights).sum(dim=1, keepdim=True)
            deviation = ((predictions - center).square() * self.model_weights).sum(dim=1).sqrt()
            value = value + spread * deviation
        ceiling = self.options.get('residual_ceiling')
        if ceiling is not None:
            value = torch.minimum(value, offset + float(ceiling))
        minimum = float(self.options['log_value_min'])
        maximum = float(self.options['log_value_max'])
        value = torch.nan_to_num(value, nan=minimum, posinf=maximum, neginf=minimum)
        return torch.where(valid, value.clamp(min=minimum, max=maximum), minimum)

    @torch.no_grad()
    def value_to_log_score(self, log_value, helicity, log_base):
        log_ratio = log_value - log_base - math.log(self.scale * 256) - self.log_hel_prob[helicity]
        return torch.logaddexp(log_ratio, torch.full_like(log_ratio, self.log_floor)).clamp(max=self.log_cap)

    @torch.no_grad()
    def log_score(self, coords, helicity, log_base):
        return self.value_to_log_score(self.log_value(coords, helicity), helicity, log_base)

    @torch.no_grad()
    def orbit(self, base, helicity):
        blocks = len(base)
        scaled = base * self.digit_scale
        integer = scaled.to(torch.long)
        fraction = scaled - integer
        uniforms = ((integer[:, None, :] ^ self.table[None, :, :]).to(torch.float64) + fraction[:, None, :]) / self.digit_scale
        coords, log_base = self.mapping.forward(uniforms.reshape(-1, 16))
        hel = helicity.repeat_interleave(self.orbit_size)
        log_ratio = self.log_score(coords, hel, log_base)
        return coords.reshape(blocks, self.orbit_size, 16), log_base.reshape(blocks, self.orbit_size), log_ratio.reshape(blocks, self.orbit_size)

    @torch.no_grad()
    def sample_torch(self, n_blocks, seed, groups_per_block=1):
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed) & ((1 << 64) - 1))
        result_coords, result_hel, result_density = [], [], []
        events_per_group = 32 // groups_per_block
        if 32 % groups_per_block:
            raise ValueError('groups_per_block must divide 32')
        for start in range(0, n_blocks, self.orbit_batch // groups_per_block):
            block_count = min(self.orbit_batch // groups_per_block, n_blocks - start)
            helicity = torch.multinomial(self.hel_prob, block_count, replacement=True, generator=generator)
            group_hel = helicity.repeat_interleave(groups_per_block)
            base = torch.rand((len(group_hel), 16), dtype=torch.float64, device=self.device, generator=generator)
            coords, log_base, log_ratio = self.orbit(base, group_hel)
            selections = torch.multinomial(torch.softmax(log_ratio, dim=1), events_per_group, replacement=True, generator=generator)
            rows = torch.arange(len(group_hel), device=self.device)[:, None]
            selected_coords = coords[rows, selections].reshape(-1, 16)
            selected_coords[:, 2] = torch.rand(len(selected_coords), dtype=torch.float64, device=self.device, generator=generator)
            normalizer = torch.logsumexp(log_ratio, dim=1) - math.log(self.orbit_size)
            density = log_base[rows, selections] + log_ratio[rows, selections] - normalizer[:, None] + self.log_hel_prob[group_hel, None]
            result_coords.append(selected_coords)
            result_hel.append(helicity)
            result_density.append(density.reshape(-1))
        return torch.cat(result_coords), torch.cat(result_hel), torch.cat(result_density)

    def sample(self, n_blocks, seed):
        coords, helicity, log_density = self.sample_torch(n_blocks, seed, self.options['groups_per_block'])
        return coords.cpu().numpy(), helicity.cpu().numpy(), log_density.cpu().numpy()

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
        outputs = []
        for start in range(0, len(coords), self.orbit_batch):
            chunk = coords[start:start + self.orbit_batch]
            hel = helicity[start:start + self.orbit_batch]
            uniforms, log_base = self.mapping.inverse(chunk)
            _, _, log_ratios = self.orbit(uniforms, hel)
            log_ratio = log_ratios[:, 0]
            normalizer = torch.logsumexp(log_ratios, dim=1) - math.log(self.orbit_size)
            outputs.append(self.log_hel_prob[hel] + log_base + log_ratio - normalizer)
        return torch.cat(outputs).cpu().numpy()


class MultiDeviceSampler:
    def __init__(self, samplers):
        self.samplers = samplers
        self.executor = ThreadPoolExecutor(max_workers=len(samplers))

    @staticmethod
    def _sample(sampler, count, seed):
        with torch.cuda.device(sampler.device):
            return sampler.sample(count, seed)

    @staticmethod
    def _log_prob(sampler, coords, helicity):
        with torch.cuda.device(sampler.device):
            return sampler.log_prob(coords, helicity)

    def sample(self, n_blocks, seed):
        boundaries = np.linspace(0, n_blocks, len(self.samplers) + 1, dtype=np.int64)
        futures = []
        for index, sampler in enumerate(self.samplers):
            count = int(boundaries[index + 1] - boundaries[index])
            if count:
                unsigned_seed = int(seed) & ((1 << 64) - 1)
                sequence = np.random.SeedSequence([unsigned_seed & 0xffffffff, unsigned_seed >> 32, index])
                local_seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
                futures.append(self.executor.submit(self._sample, sampler, count, local_seed))
        results = [future.result() for future in futures]
        return tuple(np.concatenate([result[index] for result in results]) for index in range(3))

    def log_prob(self, coords, helicity):
        if not len(coords):
            return np.empty(0, dtype=np.float64)
        boundaries = np.linspace(0, len(coords), len(self.samplers) + 1, dtype=np.int64)
        futures = []
        for index, sampler in enumerate(self.samplers):
            start, end = int(boundaries[index]), int(boundaries[index + 1])
            if end > start:
                futures.append(self.executor.submit(self._log_prob, sampler, coords[start:end], helicity[start:end]))
        return np.concatenate([future.result() for future in futures])
