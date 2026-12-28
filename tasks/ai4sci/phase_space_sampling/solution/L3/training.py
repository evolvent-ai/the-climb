from __future__ import annotations

import copy
import json
import math
import os
import shutil
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.multiprocessing as multiprocessing

from physics import physical_features
from proposal import CosetSampler, MultiDeviceSampler, VegasMap
from rejection import RejectionSampler, estimate_normalizer
from surrogate import PhysicalSurrogate
from validation import ProposalMetric, calibrate_proposal, oracle_diagnostic


class TrainingData:
    tensor_names = ['features', 'offset', 'labels', 'helicity', 'weights', 'validation', 'log_base', 'log_density', 'support']

    def __init__(self, config, device):
        self.config = config
        self.device = torch.device(device)
        self.features = []
        self.offset = []
        self.labels = []
        self.helicity = []
        self.weights = []
        self.validation = []
        self.log_base = []
        self.log_density = []
        self.support = []
        self.mapping = None
        self.blocks = 0
        self.hel_sum = np.zeros(256)
        self.hel_count = np.zeros(256)

    @torch.no_grad()
    def add(self, coords, helicity, values, log_density, hel_prob, collect=True):
        coords = coords.to(self.device, torch.float64)
        helicity = helicity.to(self.device, torch.long)
        values = values.to(self.device, torch.float64)
        log_density = log_density.to(self.device, torch.float64)
        if not bool(torch.isfinite(values).all()):
            raise RuntimeError('matrix element produced a non-finite training value')
        weights = values * torch.exp(-log_density) / 256
        if not bool(torch.isfinite(weights).all()):
            raise RuntimeError('non-finite training importance weight')
        block_hel = helicity.cpu().numpy()
        conditional = weights.reshape(-1, 32).mean(dim=1).cpu().numpy() * hel_prob[block_hel]
        self.hel_sum += np.bincount(block_hel, weights=conditional, minlength=256)
        self.hel_count += np.bincount(block_hel, minlength=256)
        mean = float(weights.mean())
        nonzero = float((values != 0).to(torch.float32).mean())
        if not collect:
            self.blocks += len(helicity)
            return mean, nonzero
        features, offset, valid = physical_features(coords, **self.config['physics'])
        event_hel = helicity.repeat_interleave(32)
        modulus = int(self.config['train']['validation_modulus'])
        val = (torch.arange(len(helicity), device=self.device) + self.blocks) % modulus == 0
        val = val.repeat_interleave(32)
        self.blocks += len(helicity)
        self.features.append(features.to(torch.float32))
        self.offset.append(offset.to(torch.float32))
        self.labels.append(values.abs().clamp(min=1e-300).log().to(torch.float32))
        self.helicity.append(event_hel)
        self.weights.append(weights.abs())
        self.validation.append(val)
        self.log_base.append(self.mapping.inverse(coords)[1].to(torch.float32))
        self.log_density.append(log_density.to(torch.float32))
        self.support.append(valid)
        return mean, nonzero

    def concatenate(self):
        tensors = []
        for name in self.tensor_names:
            chunks = getattr(self, name)
            if len(chunks) != 1:
                chunks = [torch.cat(chunks)]
                setattr(self, name, chunks)
            tensors.append(chunks[0])
        return tensors

    def helicity_probabilities(self, old):
        sums = self.hel_sum + self.hel_sum[::-1]
        counts = self.hel_count + self.hel_count[::-1]
        estimates = np.divide(sums, counts, out=old.copy(), where=counts > 0)
        estimates = np.maximum(estimates, estimates.mean() * self.config['train']['helicity_floor'])
        return estimates / estimates.sum()


def save_checkpoint(out_dir, models, edges, hel_prob, architecture, record):
    os.makedirs(out_dir, exist_ok=True)
    filenames = []
    for index, model in enumerate(models):
        filename = f'model_{index}.pt'
        temporary = os.path.join(out_dir, filename + '.tmp')
        torch.save(model.state_dict(), temporary)
        os.replace(temporary, os.path.join(out_dir, filename))
        filenames.append(filename)
    temporary = os.path.join(out_dir, 'grid.tmp.npz')
    np.savez(temporary, edges=edges, hel_prob=hel_prob)
    os.replace(temporary, os.path.join(out_dir, 'grid.npz'))
    temporary = os.path.join(out_dir, 'sampler.tmp.json')
    with open(temporary, 'w') as stream:
        json.dump({'models': filenames, 'architecture': architecture, 'training': record,
                   'physics': record.get('physics'), 'sampling': record.get('sampling')}, stream)
    os.replace(temporary, os.path.join(out_dir, 'sampler.json'))


def fit_model(model, data, steps, config, generator, deadline, edges, hel_prob):
    options = config['train']
    device = data.device
    features, offset, labels, helicity, raw_weights, validation, log_base, log_density, support = data.concatenate()
    indices = torch.where((~validation) & support)[0]
    validation_indices = torch.where(validation)[0]
    maximum_validation = int(options['validation_events'])
    if len(validation_indices) > maximum_validation:
        selection = torch.randperm(len(validation_indices), device=device, generator=generator)[:maximum_validation]
        validation_indices = validation_indices[selection]
    weights = raw_weights.clamp(min=float(options['weight_min']), max=float(options['weight_clip']))
    weights = (weights / weights.mean()).pow(float(options['weight_power'])).to(torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(options['learning_rate']),
                                  weight_decay=float(options['weight_decay']),
                                  fused=True if options.get('fused_optimizer', False) else None)
    ema = copy.deepcopy(model)
    ema.requires_grad_(False)
    model_parameters = list(model.parameters())
    ema_parameters = list(ema.parameters())
    decay = float(options['ema_decay'])
    best_model = copy.deepcopy(model)
    best_score = -1.
    start = time.perf_counter()
    metric = ProposalMetric(data, validation_indices, hel_prob, config)
    batch_size = int(options['fit_batch'])
    report_every = int(options['report_every'])
    completed = 0
    target_floor = float(options['log_target_floor'])

    def evaluate(candidate):
        candidate.eval()
        with torch.no_grad():
            predictions = torch.cat([candidate(features[chunk], helicity[chunk]) + offset[chunk]
                                     for chunk in validation_indices.split(int(options['validation_batch']))]).cpu().numpy()
        return metric(predictions)

    best_score = evaluate(model)['efficiency']
    for step in range(steps):
        if step % int(options['time_check_every']) == 0 and time.perf_counter() >= deadline:
            break
        model.train()
        selected = indices[torch.randint(len(indices), (batch_size,), device=device, generator=generator)]
        prediction = model(features[selected], helicity[selected]) + offset[selected]
        target = labels[selected].clamp(min=target_floor)
        residual = prediction - target
        loss_value = residual.square() + float(options['exponential_loss']) * torch.exp((-residual).clamp(max=float(options['residual_clip'])))
        loss_value = torch.where((labels[selected] >= target_floor) | (residual > 0), loss_value, 0.)
        loss = (weights[selected] * loss_value).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_parameters, float(options['gradient_clip']))
        fraction = step / max(steps - 1, 1)
        if options.get('deadline_learning_rate', False):
            wall_fraction = (time.perf_counter() - start) / max(deadline - start, 1e-9)
            fraction = min(1., max(fraction, wall_fraction))
        rate_factor = float(options['final_learning_rate_fraction'])
        rate = float(options['learning_rate']) * (rate_factor + (1 - rate_factor) * .5 * (1 + math.cos(math.pi * fraction)))
        for group in optimizer.param_groups:
            group['lr'] = rate
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_parameters, model_parameters, 1 - decay)
        completed = step + 1
        if completed % report_every == 0 or completed == steps:
            candidates = [model, ema]
            diagnostics = [evaluate(candidate) for candidate in candidates]
            chosen = int(np.argmax([diagnostic['efficiency'] for diagnostic in diagnostics]))
            if diagnostics[chosen]['efficiency'] > best_score:
                best_score = diagnostics[chosen]['efficiency']
                best_model.load_state_dict(candidates[chosen].state_dict())
            print(json.dumps({'fit_step': completed, 'device': str(device), 'seconds': round(time.perf_counter() - start, 1),
                              'loss': float(loss.detach()), 'raw': diagnostics[0], 'ema': diagnostics[1],
                              'best': best_score}), flush=True)
    if completed and completed % report_every and completed != steps:
        for candidate in (model, ema):
            diagnostic = evaluate(candidate)
            if diagnostic['efficiency'] > best_score:
                best_score = diagnostic['efficiency']
                best_model.load_state_dict(candidate.state_dict())
    if best_score >= 0:
        model.load_state_dict(best_model.state_dict())
    model.eval()
    return {'steps': completed, 'device': str(device), 'seconds': time.perf_counter() - start,
            'learning_rate': float(options['learning_rate']), 'validation_efficiency': best_score}


@torch.no_grad()
def compare_ensemble(models, new_model, data, config, generator, edges, hel_prob):
    features, offset, labels, helicity, weights, validation, log_base, log_density, support = data.concatenate()
    indices = torch.where(validation)[0]
    maximum = int(config['train']['validation_events'])
    if len(indices) > maximum:
        indices = indices[torch.randperm(len(indices), device=data.device, generator=generator)[:maximum]]
    predictions = []
    for chunk in indices.split(int(config['train']['validation_batch'])):
        predictions.append(torch.stack([candidate(features[chunk], helicity[chunk])
                                        for candidate in models + [new_model]], dim=1))
    predictions = torch.cat(predictions)
    current = torch.logsumexp(predictions[:, :-1], dim=1) - math.log(len(models)) + offset[indices]
    proposed = torch.logsumexp(predictions, dim=1) - math.log(len(models) + 1) + offset[indices]
    spread = float(config['sample']['ensemble_spread'])
    if spread:
        current = current + spread * predictions[:, :-1].std(dim=1, unbiased=False)
        proposed = proposed + spread * predictions.std(dim=1, unbiased=False)
    metric = ProposalMetric(data, indices, hel_prob, config)
    return metric(current.cpu().numpy()), metric(proposed.cpu().numpy())


def fit_ensemble_member(model, data, steps, config, generator, deadline, edges, hel_prob, learning_rate=None):
    if learning_rate is not None:
        config = copy.deepcopy(config)
        config['train']['learning_rate'] = float(learning_rate)
    with torch.cuda.device(data.device):
        return fit_model(model, data, steps, config, generator, deadline, edges, hel_prob)


def fit_process_worker(model, data, steps, config, seed, deadline, edges, hel_prob, learning_rate, connection):
    try:
        torch.set_num_threads(int(config['runtime']['cpu_threads']))
        torch.set_float32_matmul_precision(config['runtime']['train_matmul_precision'])
        torch.manual_seed(int(seed) % (2 ** 64))
        np.random.seed(int(seed) % (2 ** 32))
        generator = torch.Generator(device=data.device).manual_seed(int(seed) % (2 ** 64))
        result = fit_ensemble_member(model, data, steps, config, generator, deadline, edges, hel_prob, learning_rate)
        torch.cuda.synchronize(data.device)
        connection.send({'result': result})
    except BaseException:
        connection.send({'error': traceback.format_exc()})
    finally:
        connection.close()


def start_fit_process(model, data, steps, config, generator, deadline, edges, hel_prob, learning_rate=None):
    with torch.cuda.device(data.device):
        torch.cuda.empty_cache()
    context = multiprocessing.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=fit_process_worker,
                              args=(model, data, steps, config, int(generator.initial_seed()), deadline,
                                    edges, hel_prob, learning_rate, sender))
    try:
        process.start()
    except BaseException:
        receiver.close()
        raise
    finally:
        sender.close()
    return process, receiver


def stop_fit_process(job):
    process, connection = job
    if process.is_alive():
        process.terminate()
    process.join()
    connection.close()


def collect_fit_process(job, config, deadline):
    process, connection = job
    grace = float(config['train']['worker_timeout_seconds'])
    try:
        if not connection.poll(max(0., deadline - time.perf_counter()) + grace):
            raise TimeoutError('ensemble fitting worker exceeded its deadline')
        response = connection.recv()
        process.join(timeout=grace)
        if process.is_alive() or process.exitcode != 0:
            raise RuntimeError(f'ensemble fitting worker failed with exit code {process.exitcode}')
        if 'error' in response:
            raise RuntimeError(response['error'])
        return response['result']
    finally:
        stop_fit_process(job)


def replicate_training_data(data, device):
    replica = TrainingData(data.config, device)
    for name, tensor in zip(data.tensor_names, data.concatenate()):
        setattr(replica, name, [tensor.to(device)])
    return replica


def fit_primary(model, data, steps, config, generator, deadline, edges, hel_prob, auxiliary_models, phase, seed):
    options = config['train']
    if not options.get('online_ensemble', False) or int(options['ensemble_size']) < 2:
        return fit_model(model, data, steps, config, generator, deadline, edges, hel_prob), None
    member = 1 + phase % (int(options['ensemble_size']) - 1)
    device = torch.device(options['online_device'])
    replica = replicate_training_data(data, device)
    if member not in auxiliary_models:
        auxiliary_models[member] = copy.deepcopy(model).to(device)
        auxiliary_models[member].apply(reset_parameters)
    unsigned_seed = int(seed) & ((1 << 64) - 1)
    sequence = np.random.SeedSequence([unsigned_seed & 0xffffffff, unsigned_seed >> 32, member, phase])
    local_seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
    auxiliary_generator = torch.Generator(device=device).manual_seed(local_seed)
    if options.get('parallel_backend', 'thread') == 'process':
        job = start_fit_process(auxiliary_models[member], replica, steps, config, auxiliary_generator, deadline, edges, hel_prob)
        try:
            primary = fit_ensemble_member(model, data, steps, config, generator, deadline, edges, hel_prob)
            auxiliary = collect_fit_process(job, config, deadline)
        finally:
            stop_fit_process(job)
        auxiliary_models[member].eval()
    else:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(fit_ensemble_member, auxiliary_models[member], replica, steps, config,
                                     auxiliary_generator, deadline, edges, hel_prob)
            primary = fit_ensemble_member(model, data, steps, config, generator, deadline, edges, hel_prob)
            auxiliary = future.result()
    result = {'member': member, 'phase': phase, **auxiliary}
    print(json.dumps({'online_fit': result}), flush=True)
    return primary, result


def reset_parameters(module):
    if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
        module.reset_parameters()


def audit_proposals(models, edges, hel_prob, sampling, config, me, rng, deadline, primary_model=None):
    from lib.ps.metric import unweighting_efficiency

    options = config['train']
    devices = config['runtime'].get('sample_devices', [config['runtime']['sample_device']])
    audit_seed = int(rng.integers(0, 2 ** 63 - 1))
    best_models, best_sampling, best_score, records = models, sampling, -1., []
    seen = set()
    for variant in options['audit_variants']:
        if time.perf_counter() + float(options['audit_minimum_seconds']) >= deadline:
            break
        settings = copy.deepcopy(sampling)
        selection = variant.get('models', 'selected')
        if selection == 'primary':
            if primary_model is None:
                raise ValueError('primary model is required for this audit')
            candidate_models = [primary_model]
            settings.update(model_weights=[1.], ensemble_spread=0.)
        elif selection == 'selected':
            candidate_models = models
        else:
            raise ValueError(f'unknown audit model selection: {selection}')
        settings.update({key: value for key, value in variant.items() if key != 'models'})
        signature = (tuple(id(candidate) for candidate in candidate_models), json.dumps(settings, sort_keys=True))
        if signature in seen:
            continue
        seen.add(signature)
        candidate_config = copy.deepcopy(config)
        candidate_config['sample'].update(settings)
        rejection = candidate_config['sample'].get('algorithm', 'coset') == 'rejection'
        workers = [CosetSampler(copy.deepcopy(candidate_models), edges, hel_prob, candidate_config, device=device,
                               model_dtype=config['sample'].get('model_dtype', 'float32'),
                               cuda_graph=bool(config['sample'].get('cuda_graph', False)),
                               orbit_size=int(options['audit_normalization_orbit_size']) if rejection else None)
                   for device in devices]
        if rejection:
            normalization = estimate_normalizer(workers, options['audit_normalization_replicates'], audit_seed)
            workers = [RejectionSampler(worker, normalization['log_normalizer']) for worker in workers]
        candidate = MultiDeviceSampler(workers) if len(workers) > 1 else workers[0]
        try:
            coords, helicity, density = candidate.sample(int(options['audit_blocks']), audit_seed)
        finally:
            if isinstance(candidate, MultiDeviceSampler):
                candidate.executor.shutdown(wait=True)
        weights = me.weights(torch.from_numpy(coords).to(me.device), torch.from_numpy(helicity).to(me.device),
                             torch.from_numpy(density).to(me.device)).cpu().numpy()
        if not np.isfinite(weights).all():
            raise RuntimeError('non-finite audit importance weight')
        block_weights = weights.reshape(-1, 32)
        bootstrap_rng = np.random.default_rng(audit_seed)
        efficiencies = []
        for bootstrap in range(int(options['audit_bootstraps'])):
            rows = bootstrap_rng.integers(0, len(block_weights), size=len(block_weights))
            efficiencies.append(unweighting_efficiency(block_weights[rows].reshape(-1)))
        score = float(np.quantile(efficiencies, float(options['audit_quantile'])))
        result = {'models': selection, 'sampling': settings, 'efficiency': unweighting_efficiency(weights), 'score': score,
                  'integral': float(weights.mean()), 'nonzero': float(np.mean(weights > 0))}
        records.append(result)
        print(json.dumps({'proposal_audit': result}), flush=True)
        if score > best_score:
            best_models, best_sampling, best_score = candidate_models, settings, score
        del candidate, workers
    return best_models, best_sampling, records


def train_sampler(out_dir, wall_sec, seed, config):
    from lib.ps.pepper_bridge import MatrixElement

    start = time.perf_counter()
    options = config['train']
    runtime = config['runtime']
    if options.get('parallel_backend', 'thread') not in {'thread', 'process'}:
        raise ValueError('parallel_backend must be thread or process')
    torch.set_num_threads(int(runtime['cpu_threads']))
    torch.set_float32_matmul_precision(runtime['train_matmul_precision'])
    torch.manual_seed(int(seed) % (2 ** 64))
    np.random.seed(int(seed) % (2 ** 32))
    rng = np.random.default_rng(int(seed) % (2 ** 64))
    training_device = torch.device(runtime['training_device'])
    generator = torch.Generator(device=training_device).manual_seed(int(seed) % (2 ** 64))
    deadline = start + float(wall_sec) - float(options['reserve_seconds'])
    architecture = {key: config['model'][key] for key in ['width', 'depth', 'hel_features', 'canonicalize', 'interactions',
                                                        'residual_scale', 'input_features', 'output_clip', 'output_min']}
    bins = int(options['vegas_bins'])
    edges = np.tile(np.linspace(0, 1, bins + 1), (16, 1))
    hel_prob = np.ones(256) / 256
    bank = TrainingData(config, training_device)
    cache_dir = tempfile.mkdtemp(prefix='neural_coset_pepper_', dir='/tmp')
    me = MatrixElement(device_id=int(runtime['matrix_element_device']), cache_dir=cache_dir,
                       seed=int(seed), batch_size=int(options['matrix_element_batch']))
    models = []
    auxiliary_models = {}
    record = {'seed': int(seed), 'fits': [], 'physics': config['physics']}
    try:
        size = int(options['matrix_element_batch'])
        for iteration in range(int(options['vegas_iterations'])):
            count = size * int(options['vegas_batches'])
            uniforms = rng.random((count, 16))
            cells = np.minimum((uniforms * bins).astype(np.int64), bins - 1)
            left = np.take_along_axis(edges, cells.T, axis=1).T
            widths = np.take_along_axis(np.diff(edges), cells.T, axis=1).T
            coords = left + (uniforms * bins - cells) * widths
            helicity = rng.choice(256, size=count // 32, p=hel_prob)
            log_density = -np.log(bins * widths).sum(axis=1) + np.repeat(np.log(hel_prob[helicity]), 32)
            coordinates = torch.from_numpy(coords).to(me.device)
            hel = torch.from_numpy(helicity).to(me.device)
            values = me.evaluate(coordinates, hel)
            logs = torch.from_numpy(log_density).to(me.device)
            mean, nonzero = bank.add(coordinates, hel, values, logs, hel_prob, collect=False)
            weights = (values * torch.exp(-logs) / 256).cpu().numpy()
            clipped = np.minimum(np.abs(weights), np.quantile(np.abs(weights), float(options['vegas_clip_quantile'])))
            for dimension in range(16):
                if dimension == 2:
                    continue
                scores = np.bincount(cells[:, dimension], weights=clipped ** 2, minlength=bins)
                smoothing = float(options['vegas_smoothing'])
                scores = (np.r_[scores[0], scores[:-1]] + scores * smoothing + np.r_[scores[1:], scores[-1]]) / (smoothing + 2)
                scores = np.maximum(scores, scores.sum() * float(options['vegas_bin_floor']))
                scores = (scores / scores.mean()) ** float(options['vegas_power'])
                cumulative = np.r_[0, scores.cumsum()]
                edges[dimension] = np.interp(np.linspace(0, cumulative[-1], bins + 1), cumulative, edges[dimension])
            new_prob = bank.helicity_probabilities(hel_prob)
            damping = float(options['helicity_damping'])
            hel_prob = (1 - damping) * hel_prob + damping * new_prob
            print(json.dumps({'vegas_iteration': iteration, 'integral': mean, 'nonzero': nonzero,
                              'elapsed': round(time.perf_counter() - start, 1)}), flush=True)
        mapping = VegasMap(edges, me.device)
        bank.mapping = VegasMap(edges, training_device)
        for batch in range(int(options['initial_batches'])):
            uniforms = torch.from_numpy(rng.random((size, 16))).to(me.device)
            coordinates, log_base = mapping.forward(uniforms)
            hel = torch.from_numpy(rng.choice(256, size=size // 32, p=hel_prob)).to(me.device)
            logs = log_base + torch.from_numpy(np.repeat(np.log(hel_prob[hel.cpu().numpy()]), 32)).to(me.device)
            values = me.evaluate(coordinates, hel)
            bank.add(coordinates, hel, values, logs, hel_prob)
            if (batch + 1) % int(options['data_report_every']) == 0:
                print(json.dumps({'initial_batch': batch + 1, 'elapsed': round(time.perf_counter() - start, 1)}), flush=True)
        hel_prob = bank.helicity_probabilities(hel_prob)
        model = PhysicalSurrogate(**architecture).to(training_device)
        primary, auxiliary = fit_primary(model, bank, int(options['fit_steps']), config, generator, deadline,
                                         edges, hel_prob, auxiliary_models, 0, seed)
        record['fits'].append(primary)
        if auxiliary is not None:
            record.setdefault('online_fits', []).append(auxiliary)
        models = [model]
        save_checkpoint(out_dir, models, edges, hel_prob, architecture, record)
        for round_index in range(int(options['rounds'])):
            if time.perf_counter() >= deadline:
                break
            proposal = CosetSampler(copy.deepcopy(models), edges, hel_prob, config, device=me.device,
                                    orbit_size=int(options['orbit_size']), orbit_batch=int(options['orbit_batch']))
            adaptation_job = None
            adaptation_deadline = min(deadline, time.perf_counter() + float(options.get('adaptation_fit_seconds', 0)))
            if int(options.get('adaptation_fit_steps', 0)) > 0 and adaptation_deadline > time.perf_counter():
                torch.cuda.synchronize(me.device)
                adaptation_generator = torch.Generator(device=training_device).manual_seed(int(rng.integers(0, 2 ** 63 - 1)))
                adaptation_job = start_fit_process(model, bank, int(options['adaptation_fit_steps']), config,
                                                   adaptation_generator, adaptation_deadline, edges, hel_prob,
                                                   options['adaptation_fit_learning_rate'])
            try:
                for batch in range(int(options['round_batches'])):
                    if time.perf_counter() >= deadline:
                        break
                    block_count = size // 32
                    coordinates, hel, logs = proposal.sample_torch(block_count, int(rng.integers(0, 2 ** 63 - 1)))
                    values = me.evaluate(coordinates, hel)
                    mean, nonzero = bank.add(coordinates, hel, values, logs, hel_prob)
                    if (batch + 1) % int(options['data_report_every']) == 0:
                        print(json.dumps({'round': round_index, 'batch': batch + 1, 'integral': mean,
                                          'nonzero': nonzero, 'elapsed': round(time.perf_counter() - start, 1)}), flush=True)
                if adaptation_job is not None:
                    result = collect_fit_process(adaptation_job, config, adaptation_deadline)
                    record.setdefault('adaptation_fits', []).append({'round': round_index, **result})
                    print(json.dumps({'adaptation_fit': {'round': round_index, **result}}), flush=True)
            finally:
                if adaptation_job is not None:
                    stop_fit_process(adaptation_job)
                del proposal
            hel_prob = bank.helicity_probabilities(hel_prob)
            if not options['audit_proposal'] and (round_index + 1 == int(options['rounds']) or time.perf_counter() >= deadline):
                me.close()
            primary, auxiliary = fit_primary(model, bank, int(options['round_fit_steps']), config, generator, deadline,
                                             edges, hel_prob, auxiliary_models, round_index + 1, seed)
            record['fits'].append(primary)
            if auxiliary is not None:
                record.setdefault('online_fits', []).append(auxiliary)
            record['elapsed'] = time.perf_counter() - start
            save_checkpoint(out_dir, models, edges, hel_prob, architecture, record)
        if not options['audit_proposal']:
            me.close()
        ensemble_deadline = deadline - (float(options['calibration_reserve_seconds']) if options['calibrate_proposal'] else 0.)
        ensemble_devices = [torch.device(device) for device in options['ensemble_devices']]
        ensemble_data = {str(training_device): bank}
        jobs = []
        fitted = []
        for member in range(1, int(options['ensemble_size'])):
            if time.perf_counter() + float(options['minimum_ensemble_seconds']) >= ensemble_deadline:
                if member in auxiliary_models:
                    previous = next(result for result in reversed(record['online_fits']) if result['member'] == member)
                    result = {**previous, 'steps': 0, 'seconds': 0.}
                    fitted.append((member, auxiliary_models[member], result))
                continue
            device = ensemble_devices[(member - 1) % len(ensemble_devices)]
            if str(device) not in ensemble_data:
                ensemble_data[str(device)] = replicate_training_data(bank, device)
            new_model = auxiliary_models[member].to(device) if member in auxiliary_models else PhysicalSurrogate(**architecture).to(device)
            member_generator = torch.Generator(device=device).manual_seed(int(rng.integers(0, 2 ** 63 - 1)))
            jobs.append((member, new_model, ensemble_data[str(device)], member_generator))
        futures, process_jobs = [], []
        if options.get('parallel_backend', 'thread') == 'process':
            try:
                for member, candidate, data, member_generator in jobs:
                    learning_rate = options['refinement_learning_rate'] if member in auxiliary_models else None
                    job = start_fit_process(candidate, data, int(options['ensemble_steps']), config,
                                            member_generator, ensemble_deadline, edges, hel_prob, learning_rate)
                    process_jobs.append((member, candidate, job))
                for member, candidate, job in process_jobs:
                    fitted.append((member, candidate, collect_fit_process(job, config, ensemble_deadline)))
                    candidate.eval()
            finally:
                for member, candidate, job in process_jobs:
                    stop_fit_process(job)
        else:
            with ThreadPoolExecutor(max_workers=len(ensemble_devices)) as executor:
                futures = [executor.submit(fit_ensemble_member, candidate, data, int(options['ensemble_steps']), config,
                                           member_generator, ensemble_deadline, edges, hel_prob,
                                           options['refinement_learning_rate'] if member in auxiliary_models else None)
                           for member, candidate, data, member_generator in jobs]
                fitted.extend((member, candidate, future.result()) for (member, candidate, data, member_generator), future
                              in zip(jobs, futures))
        for member, new_model, result in fitted:
            if result['validation_efficiency'] < 0:
                continue
            new_model.to(training_device)
            record['fits'].append(result)
            current, proposed = compare_ensemble(models, new_model, bank, config, generator, edges, hel_prob)
            accepted = (bool(options['keep_ensemble_candidates']) or
                        proposed['efficiency'] >= current['efficiency'] * (1 + float(options['minimum_ensemble_gain'])))
            evaluation = {'member': member, 'current': current, 'proposed': proposed, 'accepted': accepted}
            record.setdefault('ensemble_evaluations', []).append(evaluation)
            print(json.dumps({'ensemble_evaluation': evaluation}), flush=True)
            if accepted:
                models.append(new_model)
            save_checkpoint(out_dir, models, edges, hel_prob, architecture, record)
        del ensemble_data, jobs, futures, process_jobs, fitted
        if options['calibrate_proposal']:
            models, sampling, calibration = calibrate_proposal(models, bank, edges, hel_prob, config, generator, deadline)
            record['sampling'] = sampling
            record['proposal_calibration'] = calibration
            print(json.dumps({'proposal_calibration': calibration}), flush=True)
        if options['audit_proposal']:
            sampling = {key: config['sample'][key] for key in ['model_weights', 'ensemble_spread', 'residual_ceiling']}
            sampling.update(record.get('sampling') or {})
            models, sampling, audits = audit_proposals(models, edges, hel_prob, sampling, config, me, rng, deadline, model)
            record['sampling'] = sampling
            record['proposal_audits'] = audits
        me.close()
        if config['sample'].get('algorithm', 'coset') == 'rejection':
            normalization_config = copy.deepcopy(config)
            normalization_config['sample'].update(record.get('sampling') or {})
            devices = runtime.get('sample_devices', [runtime['sample_device']])
            workers = [CosetSampler(copy.deepcopy(models), edges, hel_prob, normalization_config, device=device,
                                   model_dtype=config['sample'].get('model_dtype', 'float32'),
                                   cuda_graph=bool(config['sample'].get('cuda_graph', False)),
                                   orbit_size=int(options['normalization_orbit_size']),
                                   orbit_batch=int(options['normalization_orbit_batch']))
                       for device in devices]
            normalization = estimate_normalizer(workers, options['normalization_replicates'],
                                                int(rng.integers(0, 2 ** 63 - 1)))
            relative_error = normalization['standard_error'] / normalization['normalizer']
            record['normalization'] = normalization
            algorithm = 'rejection' if relative_error <= float(options['normalization_max_relative_error']) else 'coset'
            record.setdefault('sampling', {}).update(algorithm=algorithm)
            for key in ['score_cap', 'density_floor', 'density_scale', 'model_dtype']:
                record['sampling'][key] = config['sample'][key]
            print(json.dumps({'normalization': normalization, 'algorithm': algorithm}), flush=True)
            del workers
    finally:
        me.close()
        shutil.rmtree(cache_dir, ignore_errors=True)
    record['elapsed'] = time.perf_counter() - start
    record['matrix_element_events'] = me.n_events
    if options.get('debug_cache_path'):
        torch.save([tensor.cpu() for tensor in bank.concatenate()], options['debug_cache_path'])
    save_checkpoint(out_dir, models, edges, hel_prob, architecture, record)
    print(json.dumps({'training_complete': record}), flush=True)
