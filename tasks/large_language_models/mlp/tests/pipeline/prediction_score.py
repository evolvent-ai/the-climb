"""Trusted BPB computation over sandboxed architecture predictions.

Only input tokens cross the RPC boundary. The candidate never receives target
tensors or mounts /hidden; it returns hidden states, not a score or a loss.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import sys
import tempfile
import time

from .checkpoint_view import checkpoint_view


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load trusted module: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def score(run_dir, source_dir, tests_dir, task, eval_bin, eval_meta, python, wall, *,
          shape=(49152, 576), sequence_length=2048, batch=16, device="cuda", report_path=None):
    import torch
    import torch.nn.functional as F

    deadline = time.monotonic() + wall
    checkpoint = torch.load(Path(run_dir) / 'ckpt.pt', map_location='cpu', weights_only=True)
    vocab_size, width = shape
    head = checkpoint['model']['embed.weight']
    if type(head) is not torch.Tensor or tuple(head.shape) != shape:
        raise ValueError('Unexpected frozen LM head shape')
    head = head.to(device)
    del checkpoint
    data = load_module(Path(tests_dir) / '_handout/climb/data.py', 'task_private_eval_data')
    stream = data.TokenStream(eval_bin)
    metadata = data.load_meta(eval_meta)
    executor = load_module(Path(os.environ.get('TASK_INFRA_DIR', '/opt/task_infra')) / 'candidate_exec.py',
                           'task_prediction_executor')
    worker = Path(source_dir) / '_task_prediction_worker.py'
    shutil.copyfile(Path(__file__).with_name('prediction_worker.py'), worker)
    # The public worker is created after source capture under umask 077.
    worker.chmod(0o644)
    # This path is fresh, contains no hidden data, and is mounted read-only.
    env = dict(PATH='/usr/local/bin:/usr/bin:/bin', HOME='/tmp', PYTHONPATH=source_dir,
               OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
               HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               PYTHONDONTWRITEBYTECODE='1', FLA_TILELANG='0',
               PYTORCH_ALLOC_CONF='expandable_segments:True')
    if task == 'linear_attention':
        cfg = json.loads((Path(run_dir) / 'meta.json').read_text()).get('config', {})
        backend = str(cfg.get('fla_tilelang', '0'))
        env['FLA_TILELANG'] = backend if backend in ('0', '1') else '0'
    sequence_id = 0
    buffered = b''
    with checkpoint_view(run_dir) as checkpoint_dir, \
            tempfile.TemporaryDirectory(prefix='task_prediction_') as temporary:
        exchange = Path(temporary) / 'exchange'
        exchange.mkdir()
        # The candidate uid must be able to traverse the fresh parent directory.
        os.chmod(temporary, 0o755)
        with (Path(temporary) / 'stderr.log').open('wb') as stderr:
            process = executor.popen(
                [python, str(worker), '--task', task, '--checkpoint', checkpoint_dir, '--device', device],
                artifact_dir=source_dir, exchange_dir=str(exchange),
                venv_dir=str(Path(python).parent.parent), env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                ro_binds=[checkpoint_dir])
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ)

            def receive():
                nonlocal buffered
                while b'\n' not in buffered:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise subprocess.TimeoutExpired('prediction', wall)
                    chunk = os.read(process.stdout.fileno(), 8192)
                    if not chunk:
                        raise RuntimeError('Prediction worker stopped before returning a result')
                    buffered += chunk
                    if len(buffered) > 8192:
                        raise ValueError('Oversized prediction response')
                line, buffered = buffered.split(b'\n', 1)
                return json.loads(line)

            def predict(tokens):
                nonlocal sequence_id
                sequence_id += 1
                fd, name = tempfile.mkstemp(prefix='input_', dir=temporary)
                try:
                    with os.fdopen(fd, 'wb') as file:
                        torch.save(tokens.cpu(), file)
                    os.chmod(name, 0o644)
                    os.replace(name, exchange / 'tokens.pt')
                finally:
                    if os.path.exists(name):
                        os.unlink(name)
                process.stdin.write((json.dumps({'id': sequence_id}) + '\n').encode())
                process.stdin.flush()
                if receive() != {'id': sequence_id}:
                    raise ValueError('Unexpected prediction response')
                fd = os.open(exchange / 'hidden.pt', os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(fd, 'rb') as file:
                    if os.fstat(file.fileno()).st_size > tokens.numel() * width * 4 + 1_000_000:
                        raise ValueError('Oversized hidden-state tensor')
                    hidden = torch.load(file, map_location='cpu', weights_only=True)
                if (type(hidden) is not torch.Tensor or
                        tuple(hidden.shape) != (*tokens.shape, width) or
                        hidden.dtype not in (torch.float32, torch.bfloat16, torch.float16) or
                        not torch.isfinite(hidden).all()):
                    raise ValueError('Invalid hidden-state tensor')
                return hidden

            try:
                if receive() != {'ready': True}:
                    raise ValueError('Prediction worker did not initialize')
                nll, ntok = 0., 0
                for index, (tokens, targets) in enumerate(data.eval_windows(stream, sequence_length, batch)):
                    hidden = predict(tokens)
                    # Fixed-shape future perturbations check causal prediction
                    # without adding another compiler specialization.
                    if index % 128 == 0:
                        cut = min(sequence_length // 2, (257, 769, 1281, 1793)[(index // 128) % 4])
                        changed = tokens.clone()
                        generator = torch.Generator().manual_seed(1087 + index)
                        changed[:, cut:] = torch.randint(vocab_size, changed[:, cut:].shape, generator=generator)
                        probe = predict(changed)
                        before = hidden[:, :cut].float()
                        error = ((probe[:, :cut].float() - before).norm(dim=-1) /
                                 before.norm(dim=-1).clamp_min(1e-6)).max()
                        if float(error) > .05:
                            raise ValueError(f'Noncausal predictions: prefix relative error {float(error)}')
                    h, targets = hidden.to(device).reshape(-1, width), targets.to(device).reshape(-1)
                    total = torch.zeros((), dtype=torch.float32, device=device)
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                        for hc, tc in zip(h.chunk(8), targets.chunk(8)):
                            logits = F.linear(hc, head).float()
                            total = total + F.cross_entropy(logits, tc, reduction='sum', ignore_index=-1)
                    nll += float(total)
                    ntok += int((targets >= 0).sum())
                    if time.monotonic() > deadline:
                        raise subprocess.TimeoutExpired('prediction', wall)
                if ntok != int(metadata['n_tokens']) - 1:
                    raise ValueError('Evaluation token count mismatch')
                bpb = nll / (math.log(2) * int(metadata['n_bytes']))
                if report_path:
                    Path(report_path).write_text(json.dumps(dict(
                        bpb=round(bpb, 5), nll_sum=nll, n_tokens=ntok,
                        n_bytes=int(metadata['n_bytes']), loss_per_token=round(nll / ntok, 5),
                        bytes_per_token=round(int(metadata['n_bytes']) / ntok, 4),
                        wall_sec=wall - max(deadline - time.monotonic(), 0),
                        protocol='trusted_bpb_from_sandboxed_predictions'), indent=2) + '\n')
                return bpb
            finally:
                selector.close()
                try:
                    process.stdin.write(b'{"op":"close"}\n')
                    process.stdin.flush()
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait(timeout=5)
                for pipe in (process.stdin, process.stdout):
                    try:
                        pipe.close()
                    except OSError:
                        # A dead worker may leave buffered stdin unwritable.
                        # Preserve the original error and its stderr below.
                        pass
                if process.returncode:
                    stderr.flush()
                    print((Path(temporary) / 'stderr.log').read_text(errors='replace')[-3000:], file=sys.stderr)
