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
import shutil
import subprocess
import sys
import time

from .causal_audit import (AUDIT_REQUESTS_PER_WORKER, LENGTH_AUDITS, audit_rows,
                           aggregate_boundary_nll, aggregate_cross_nll, audit_predictions,
                           boundary_nll_error, private_rng, relative_error)
from .checkpoint_view import checkpoint_view
from .model_contract import validate_checkpoint
from .prediction_rpc import prediction_worker


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load trusted module: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def score(run_dir, source_dir, tests_dir, task, eval_bin, eval_meta, python, wall,
          *, audit_log=None):
    import torch
    import torch.nn.functional as F

    started = time.monotonic()
    deadline = started + wall
    checkpoint = torch.load(Path(run_dir) / 'ckpt.pt', map_location='cpu', weights_only=True)
    head = validate_checkpoint(checkpoint) if task == 'residual_connection' else checkpoint['model']['embed.weight']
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
    worker = Path(source_dir) / '_task_prediction_worker.py'
    shutil.copyfile(Path(__file__).with_name('prediction_worker.py'), worker)
    worker.chmod(0o644)
    env = dict(PATH='/usr/local/bin:/usr/bin:/bin', HOME='/tmp', PYTHONPATH=source_dir,
               OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
               HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               PYTHONDONTWRITEBYTECODE='1', FLA_TILELANG='0',
               PYTORCH_ALLOC_CONF='expandable_segments:True')
    if task == 'linear_attention':
        cfg = json.loads((Path(run_dir) / 'meta.json').read_text()).get('config', {})
        backend = str(cfg.get('fla_tilelang', '0'))
        env['FLA_TILELANG'] = backend if backend in ('0', '1') else '0'
    n_windows = (stream.total - 2) // 2048 + 1
    rng = private_rng()
    n_batches = (n_windows + 15) // 16
    replay_batch = rng.randrange(n_batches)
    sampled = []
    with checkpoint_view(run_dir) as checkpoint_dir:
        open_worker = partial(prediction_worker, executor, python=python, worker=worker,
                              source_dir=source_dir, checkpoint_dir=checkpoint_dir, env=env,
                              task=task, deadline=deadline, wall=wall)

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
            with open_worker() as predict_perturbed:
                for item in sampled[offset:offset + AUDIT_REQUESTS_PER_WORKER]:
                    tokens = item['tokens']
                    if item['replay'] is not None:
                        replay_error = relative_error(item['replay'], fresh_predict(tokens))
                        if audit_log is not None:
                            audit_log.append(dict(kind='replay', batch=item['index'],
                                                  shape=list(tokens.shape),
                                                  score_relative_error=replay_error))
                    record = audit_predictions(tokens, item['hidden'], predict_perturbed,
                                               stream, rng, rows=item['rows'],
                                               score_boundary=partial(
                                                   boundary_nll_error, targets=item['targets'],
                                                   head=head, nll_to_bpb=nll_to_bpb))
                    boundary_records.append(record)
                    if audit_log is not None:
                        audit_log.append(dict(kind='scored', batch=item['index'], **record))
                    if short_checks < LENGTH_AUDITS:
                        length = rng.randrange(256, 2048)
                        shorter = tokens[:, :length]
                        # Different context lengths can select different
                        # causal routes; compare within the same length.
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
        return nll / (math.log(2) * int(metadata['n_bytes']))
