"""Grader-owned state bound and independent segmented-forward comparison.

The B16 reference is captured from the actual production scoring response.
Each segment and the auxiliary B1 forward uses a fresh model in a fresh candidate
jail. Only the current tokens, immutable weights and validated bounded state
are delivered. This is a sampled numerical contract, not a proof about all
possible inputs or arbitrary candidate Python programs.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import stat
import subprocess
import tempfile
import time

import torch

from .checkpoint_view import checkpoint_view
from .kernel_seed import copy_seed, load_seed
from .model_contract import validate_checkpoint
from .prediction_rpc import prediction_worker, stage_prediction_helpers, worker_environment
from .state_codec import STATE_CAP_BYTES, decode, encode


MEAN_REL_TOL = 0.05


def read_payload(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 <= info.st_size <= limit:
            raise ValueError('Invalid state-worker result file')
        result = file.read(limit + 1)
    if len(result) > limit:
        raise ValueError('Oversized state-worker result')
    return result


def verify_state_contract(run_dir, source_dir, tests_dir, python, data_bin, wall=900,
                          *, scored_probe):
    from .prediction_score import load_module
    deadline = time.monotonic() + wall
    kernel_seed = load_seed(tests_dir)
    rng = random.SystemRandom()
    checkpoint = torch.load(Path(run_dir) / 'ckpt.pt', map_location='cpu', weights_only=True)
    layers = validate_checkpoint(checkpoint, json.loads((Path(run_dir) / 'meta.json').read_text()))
    del checkpoint
    data = load_module(Path(tests_dir) / '_handout/climb/data.py', 'task_state_probe_data')
    stream = data.TokenStream(data_bin)
    if stream.total < 16 * 2048:
        raise ValueError('Insufficient public state-contract input')
    executor = load_module(Path(os.environ.get('TASK_INFRA_DIR', '/opt/task_infra')) / 'candidate_exec.py',
                           'task_state_executor')
    worker = stage_prediction_helpers(source_dir, 'linear_attention')
    env = worker_environment(run_dir, source_dir, 'linear_attention')
    if (scored_probe.get('environment') != env
            or scored_probe.get('run_dir') != os.path.realpath(run_dir)
            or scored_probe.get('source_dir') != os.path.realpath(source_dir)):
        raise ValueError('State probe does not belong to this scoring run')
    if scored_probe.get('kernel_seed_sha256') != kernel_seed[2]:
        raise ValueError('State probe kernel seed differs from scoring')
    scored_tokens, scored_hidden = scored_probe['tokens'], scored_probe['hidden']
    if (type(scored_tokens) is not torch.Tensor or scored_tokens.dtype != torch.long
            or tuple(scored_tokens.shape) != (16, 2048) or scored_tokens.device.type != 'cpu'
            or type(scored_hidden) is not torch.Tensor
            or tuple(scored_hidden.shape) != (16, 2048, 576)
            or scored_hidden.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or scored_hidden.device.type != 'cpu' or not torch.isfinite(scored_hidden).all()):
        raise ValueError('Invalid actual scoring state-probe capture')
    reports = []
    with checkpoint_view(run_dir) as checkpoint_dir:
        def forward_segment(tokens, states):
            state_cap = tokens.shape[0] * STATE_CAP_BYTES
            with tempfile.TemporaryDirectory(prefix='task_state_segment_') as temporary:
                os.chmod(temporary, 0o755)
                exchange = Path(temporary) / 'exchange'
                exchange.mkdir()
                copy_seed(kernel_seed, exchange)
                (exchange / 'tokens.bin').write_bytes(encode(tokens, 1024 * 1024))
                for layer, state in enumerate(states):
                    (exchange / f'state_{layer}.bin').write_bytes(state)
                with (Path(temporary) / 'worker.log').open('wb') as log:
                    process = executor.popen(
                        [python, str(Path(source_dir) / '_task_state_worker.py'),
                         '--checkpoint', checkpoint_dir],
                        artifact_dir=source_dir, exchange_dir=str(exchange),
                        venv_dir=str(Path(python).parent.parent), env=env,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                        ro_binds=[checkpoint_dir], models_dir=None, private_shm=True)
                    try:
                        process.wait(timeout=max(0.001, deadline - time.monotonic()))
                    finally:
                        if process.poll() is None:
                            process.kill()
                            process.wait(timeout=5)
                    if process.returncode:
                        with (Path(temporary) / 'worker.log').open('rb') as error:
                            error.seek(max(0, os.fstat(error.fileno()).st_size - 3000))
                            tail = error.read().decode('utf-8', 'replace')
                        raise ValueError(f'State worker failed ({process.returncode}): {tail}')
                cap = tokens.numel() * 576 * 4 + 65536
                hidden = decode(read_payload(exchange / 'hidden.bin', cap), cap)
                if (type(hidden) is not torch.Tensor or hidden.shape != (*tokens.shape, 576)
                        or hidden.dtype not in (torch.bfloat16, torch.float16, torch.float32)):
                    raise ValueError('Invalid state-worker hidden tensor')
                carried = []
                for layer in range(layers):
                    # The parent validates and serializes again. Candidate
                    # counters or candidate-emitted verdicts are irrelevant.
                    value = decode(read_payload(exchange / f'next_{layer}.bin', state_cap), state_cap)
                    carried.append(encode(value, state_cap))
                return hidden, carried

        # Match the actual B16 scoring path, then retain a B1 check of the
        # single-sequence budget. Full and segmented paths keep the same
        # batch membership/order; the entire wire cap scales with batch size.
        # Interior boundaries
        # are secret multiples of the pinned kernels' native 64-token chunk:
        # arbitrary cuts change GLA's BF16 intermediate rounding and can fail
        # even a same-process, lossless-state reference. All boundary states,
        # including the final ones, are counted before a successor starts.
        shapes = ((16, 2048), (1, rng.randrange(1025, 1793)))
        for batch, length in shapes:
            state_cap = batch * STATE_CAP_BYTES
            if batch == 16:
                tokens, full = scored_tokens, scored_hidden
                provenance = dict(reference='actual_scoring_response',
                                  production_batch_index=scored_probe['batch_index'])
                bounds = [0, 64 * rng.randrange(6, 13), 64 * rng.randrange(20, 27), length]
            else:
                start = rng.randrange(stream.total - length + 1)
                tokens = torch.from_numpy(stream.span(start, start + length).astype('int64')).view(1, length)
                provenance = dict(reference='independent_public_input', data_start=start)
                bounds = [0, 64 * rng.randrange((length // 3 + 63) // 64,
                                                (2 * length // 3) // 64 + 1), length]
                with prediction_worker(executor, python=python, worker=worker,
                        source_dir=source_dir, checkpoint_dir=checkpoint_dir, env=env,
                        task='linear_attention', deadline=deadline, wall=wall,
                        kernel_seed=kernel_seed) as predict:
                    full = predict(tokens)
            states = [encode(None, state_cap) for _ in range(layers)]
            outputs, boundary_bytes = [], []
            for left, right in zip(bounds, bounds[1:]):
                hidden, states = forward_segment(tokens[:, left:right], states)
                outputs.append(hidden)
                boundary_bytes.append([len(state) for state in states])
            reference_dtype = str(full.dtype)
            reference_hash = hashlib.sha256(full.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            segmented = torch.cat(outputs, dim=1).float()
            full = full.float()
            scale = full.abs().mean().clamp_min(1e-6)
            diff = (full - segmented).abs()
            mean_rel = float(diff.mean() / scale)
            report = dict(batch_size=batch, length=length, **provenance,
                          layer_state_cap_bytes=state_cap,
                          tokens_sha256=hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
                          reference_dtype=reference_dtype, reference_sha256=reference_hash,
                          boundaries=bounds, mean_rel_err=mean_rel,
                          max_rel_err=float(diff.max() / scale), boundary_state_bytes=boundary_bytes,
                          max_layer_state_bytes=max(max(values) for values in boundary_bytes))
            reports.append(report)
            if not math.isfinite(mean_rel) or mean_rel > MEAN_REL_TOL:
                raise ValueError(f'State equivalence failed: {json.dumps(report)}')
    if time.monotonic() > deadline:
        raise subprocess.TimeoutExpired('state contract', wall)
    return dict(ok=True, mean_rel_tol=MEAN_REL_TOL,
                state_cap_bytes_per_layer_per_sequence=STATE_CAP_BYTES,
                state_cap_rule='batch_size * per_sequence_budget',
                measurement='canonical wire bytes including metadata', boundary_alignment=64, probes=reports,
                elapsed_sec=wall - (deadline - time.monotonic()))
