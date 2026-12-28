from __future__ import annotations

import json
import os
import copy

import numpy as np
import torch

from proposal import CosetSampler, MultiDeviceSampler
from rejection import RejectionSampler
from surrogate import PhysicalSurrogate


def train(out_dir: str, wall_sec: float, seed: int, config: dict) -> None:
    from training import train_sampler
    train_sampler(out_dir, wall_sec, seed, config)


def load(ckpt_dir: str, config: dict):
    torch.set_num_threads(int(config['runtime']['cpu_threads']))
    torch.set_float32_matmul_precision(config['runtime']['matmul_precision'])
    with open(os.path.join(ckpt_dir, 'sampler.json')) as stream:
        metadata = json.load(stream)
    if metadata.get('physics') or metadata.get('sampling'):
        config = copy.deepcopy(config)
    if metadata.get('physics'):
        config['physics'] = metadata['physics']
    config['sample'].update(metadata.get('sampling') or {})
    torch.manual_seed(int(metadata.get('training', {}).get('seed', 0)) % (2 ** 64))
    models = []
    for name in metadata['models']:
        model = PhysicalSurrogate(**metadata['architecture'])
        model.load_state_dict(torch.load(os.path.join(ckpt_dir, name), map_location='cpu', weights_only=True))
        models.append(model)
    with np.load(os.path.join(ckpt_dir, 'grid.npz')) as arrays:
        edges, hel_prob = arrays['edges'], arrays['hel_prob']
    devices = config['runtime'].get('sample_devices', [config['runtime']['sample_device']])
    dtype = config['sample'].get('model_dtype', 'float32')
    cuda_graph = bool(config['sample'].get('cuda_graph', False))
    algorithm = config['sample'].get('algorithm', 'coset')
    if algorithm not in {'coset', 'rejection'}:
        raise ValueError('sampling algorithm must be coset or rejection')
    workers = [CosetSampler(models if len(devices) == 1 else copy.deepcopy(models), edges, hel_prob, config,
                           device=device, model_dtype=dtype, cuda_graph=cuda_graph,
                           orbit_size=1 if algorithm == 'rejection' else None)
               for device in devices]
    if algorithm == 'rejection':
        log_normalizer = metadata['training']['normalization']['log_normalizer']
        workers = [RejectionSampler(worker, log_normalizer) for worker in workers]
    return workers[0] if len(workers) == 1 else MultiDeviceSampler(workers)
