"""Trusted BPB computation over sandboxed architecture predictions.

Only input tokens cross the RPC boundary. Targets and the frozen LM head stay
in the parent. Secret finite causal audits sample actual scoring responses;
they provide statistical checks, not a general proof for arbitrary Python.
"""
from __future__ import annotations

from functools import partial
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .causal_audit import (AUDIT_REQUESTS_PER_WORKER, LENGTH_AUDITS, audit_rows,
                           aggregate_boundary_nll, aggregate_cross_nll, audit_predictions,
                           boundary_nll_error, private_rng, relative_error)
from .checkpoint_view import checkpoint_view
from .kernel_seed import load_seed
from .model_contract import validate_checkpoint
from .prediction_rpc import (prediction_worker, stage_prediction_helpers,
                             synthetic_compile_cache, worker_environment)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load trusted module: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def score(run_dir, source_dir, tests_dir, task, eval_bin, eval_meta, python, wall,
          *, audit_log=None, state_probe=None):
    import torch
    import torch.nn.functional as F

    started = time.monotonic()
    deadline = started + wall
    kernel_seed = load_seed(tests_dir)
    checkpoint = torch.load(Path(run_dir) / 'ckpt.pt', map_location='cpu', weights_only=True)
    if task == 'linear_attention':
        validate_checkpoint(checkpoint, json.loads((Path(run_dir) / 'meta.json').read_text()))
    head = checkpoint['model']['embed.weight']
    if type(head) is not torch.Tensor or tuple(head.shape) != (49152, 576):
        raise ValueError('Unexpected frozen LM head shape')
    head = head.cuda()
    del checkpoint
    data = load_module(Path(tests_dir) / '_handout/climb/data.py', 'task_private_eval_data')
    stream = data.TokenStream(eval_bin)
    metadata = data.load_meta(eval_meta)
    if (stream.total < 2 or int(metadata['n_tokens']) != stream.total or
            int(metadata['n_bytes']) <= 0):
        raise ValueError('Invalid evaluation coverage or byte count')
    executor = load_module(Path(os.environ.get('TASK_INFRA_DIR', '/opt/task_infra')) / 'candidate_exec.py',
                           'task_prediction_executor')
    worker = stage_prediction_helpers(source_dir, task)
    env = worker_environment(run_dir, source_dir, task)
    n_windows = (stream.total - 2) // 2048 + 1
    rng = private_rng()
    n_batches = (n_windows + 15) // 16
    if state_probe is not None:
        if state_probe or task != 'linear_attention':
            raise ValueError('Expected an empty linear state-probe capture')
        full_batches = (stream.total - 1) // (16 * 2048)
        if not full_batches:
            raise ValueError('State contract requires a complete production batch')
        replay_batch = rng.randrange(full_batches)
    else:
        replay_batch = rng.randrange(n_batches)
    captured = None
    sampled = []
    with checkpoint_view(run_dir) as checkpoint_dir, synthetic_compile_cache(
            executor, python=python, worker=worker, source_dir=source_dir,
            checkpoint_dir=checkpoint_dir, env=env, task=task, deadline=deadline,
            wall=wall, kernel_seed=kernel_seed) as warmup_cache:
        open_worker = partial(prediction_worker, executor, python=python, worker=worker,
                              source_dir=source_dir, checkpoint_dir=checkpoint_dir, env=env,
                              task=task, deadline=deadline, wall=wall, kernel_seed=kernel_seed,
                              warmup_cache=warmup_cache)

        def fresh_predict(tokens):
            with open_worker() as predict:
                return predict(tokens)

        with open_worker() as predict:
            nll, ntok = 0., 0
            for index, (tokens, targets) in enumerate(data.eval_windows(stream, 2048, 16)):
                hidden = predict(tokens)
                rows = audit_rows(tokens.shape[0], rng)
                # Capture only chosen rows, not views retaining whole-batch
                # storage. Preserve the COMPLETE input batch for interventions
                # so the numerical kernel shape and row neighbours are stable.
                sampled.append(dict(index=index, tokens=tokens.clone(), rows=rows,
                                    hidden=hidden[rows].clone(),
                                    targets=targets[rows].clone(),
                                    replay=hidden.clone() if index == replay_batch else None))
                if state_probe is not None and index == replay_batch:
                    captured = dict(batch_index=index, tokens=tokens.clone(), hidden=hidden.clone(),
                                    environment=env.copy(), run_dir=os.path.realpath(run_dir),
                                    source_dir=os.path.realpath(source_dir), kernel_seed_sha256=kernel_seed[2])
                h, targets = hidden.cuda().reshape(-1, 576), targets.cuda().reshape(-1)
                total = torch.zeros((), dtype=torch.float32, device='cuda')
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    for hc, tc in zip(h.chunk(8), targets.chunk(8)):
                        logits = F.linear(hc, head).float()
                        total = total + F.cross_entropy(logits, tc, reduction='sum', ignore_index=-1)
                nll += float(total)
                ntok += int((targets >= 0).sum())
                if time.monotonic() > deadline:
                    raise subprocess.TimeoutExpired('prediction', wall)
        if ntok != int(metadata['n_tokens']) - 1 or not math.isfinite(nll):
            raise ValueError('Evaluation coverage or NLL mismatch')
        if len(sampled) != n_batches:
            raise ValueError('Causal audit batch coverage mismatch')
        nll_to_bpb = ntok / (math.log(2) * int(metadata['n_bytes']))
        rng.shuffle(sampled)
        short_checks = 0
        boundary_records = []
        # Score/original replay and perturbed streams never share a jail or
        # writable directory. Each bounded perturbed-only worker sees distinct
        # source batches once, in a parent-secret order; it never sees their
        # originals or the captured hidden-state references.
        for offset in range(0, len(sampled), AUDIT_REQUESTS_PER_WORKER):
            group = sampled[offset:offset + AUDIT_REQUESTS_PER_WORKER]
            for item in group:
                if item['replay'] is not None:
                    replay_error = relative_error(item['replay'], fresh_predict(item['tokens']))
                    if audit_log is not None:
                        audit_log.append(dict(kind='replay', batch=item['index'],
                                              shape=list(item['tokens'].shape),
                                              score_relative_error=replay_error))
            with open_worker() as predict_perturbed:
                for item in group:
                    tokens = item['tokens']
                    record = audit_predictions(tokens, item['hidden'], predict_perturbed,
                                               stream, rng, rows=item['rows'],
                                               score_boundary=partial(
                                                   boundary_nll_error, targets=item['targets'],
                                                   head=head, nll_to_bpb=nll_to_bpb))
                    boundary_records.append(record)
                    if audit_log is not None:
                        audit_log.append(dict(kind='scored', batch=item['index'], **record))
                    if time.monotonic() > deadline:
                        raise subprocess.TimeoutExpired('prediction', wall)
            # Only one candidate model owns the GPU at a time, including
            # independent original/perturbed variable-length forwards.
            for item in group[:max(0, LENGTH_AUDITS - short_checks)]:
                length = rng.randrange(256, 2048)
                shorter = item['tokens'][:, :length]
                original = fresh_predict(shorter)
                record = audit_predictions(shorter, original, fresh_predict, stream, rng)
                if audit_log is not None:
                    audit_log.append(dict(kind='length', batch=item['index'], **record))
                short_checks += 1
                if time.monotonic() > deadline:
                    raise subprocess.TimeoutExpired('prediction', wall)
        boundary_summary = aggregate_boundary_nll(boundary_records, nll_to_bpb)
        cross_summary = aggregate_cross_nll(boundary_records, int(metadata['n_bytes']))
        if audit_log is not None:
            audit_log.append(dict(kind='coverage', production_batches=n_batches,
                                  source_sequences=n_windows,
                                  captured_rows=sum(len(item['rows']) for item in sampled),
                                  checked_rows=sum(len(item['checked_rows']) for item in boundary_records),
                                  temporal_rows=sum(item['temporal_rows'] for item in boundary_records),
                                  cross_rows=sum(item['cross_rows'] for item in boundary_records),
                                  modes={mode: sum(item['mode'] == mode for item in boundary_records)
                                         for mode in ('mixed', 'temporal', 'cross')},
                                  power_exponent=n_windows * min(
                                      item['temporal_inclusion_probability'] for item in boundary_records),
                                  requests_per_worker=AUDIT_REQUESTS_PER_WORKER))
            audit_log.append(dict(kind='boundary_score_effect', **boundary_summary))
            audit_log.append(dict(kind='cross_score_effect', **cross_summary))
            audit_log.append(dict(kind='score_totals', nll=nll, n_targets=ntok,
                                  n_bytes=int(metadata['n_bytes']), source_sequences=n_windows,
                                  wall_seconds=time.monotonic() - started))
        bpb = nll / (math.log(2) * int(metadata['n_bytes']))
    if time.monotonic() > deadline:
        raise subprocess.TimeoutExpired('prediction', wall)
    if state_probe is not None:
        if captured is None:
            raise ValueError('Missing actual scoring state-probe capture')
        state_probe.update(captured)
    return bpb
