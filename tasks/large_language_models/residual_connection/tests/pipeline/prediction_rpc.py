"""Task-local bounded prediction RPC, always inside the shared candidate jail."""
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import selectors
import stat
import subprocess
import sys
import tempfile
import time


@contextmanager
def prediction_worker(executor, *, python, worker, source_dir, checkpoint_dir, env,
                      task, deadline, wall):
    """Yield predict(tokens); every entry owns a new process and writable tree.

    The scoring worker and audit workers use this identical entrypoint. No
    request field, command-line flag or environment variable identifies probes.
    Only the checkpoint and source are shared, both mounted read-only.
    """
    import torch

    with tempfile.TemporaryDirectory(prefix='task_prediction_') as temporary:
        exchange = Path(temporary) / 'exchange'
        exchange.mkdir()
        os.chmod(temporary, 0o755)
        with (Path(temporary) / 'stderr.log').open('wb') as stderr:
            process = executor.popen(
                [python, str(worker), '--task', task, '--checkpoint', checkpoint_dir],
                artifact_dir=source_dir, exchange_dir=str(exchange),
                venv_dir=str(Path(python).parent.parent), env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                ro_binds=[checkpoint_dir], models_dir=None, private_shm=True)
            selector = selectors.DefaultSelector()
            buffered = b''
            sequence_id = 0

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
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired('prediction', wall)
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
                # Snapshot bounded regular-file bytes before deserializing. A
                # candidate-controlled FIFO, symlink or later rewrite must not
                # become an unbounded root-side read or alter the loaded bytes.
                limit = tokens.numel() * 576 * 4 + 1_000_000
                fd = os.open(exchange / 'hidden.pt', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, 'rb') as file:
                    info = os.fstat(file.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                        raise ValueError('Invalid hidden-state file')
                    payload = file.read(limit + 1)
                if len(payload) > limit:
                    raise ValueError('Oversized hidden-state tensor')
                (exchange / 'hidden.pt').unlink()
                hidden = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
                if (type(hidden) is not torch.Tensor or
                        tuple(hidden.shape) != (*tokens.shape, 576) or
                        hidden.dtype not in (torch.float32, torch.bfloat16, torch.float16) or
                        not torch.isfinite(hidden).all()):
                    raise ValueError('Invalid hidden-state tensor')
                return hidden

            try:
                selector.register(process.stdout, selectors.EVENT_READ)
                if receive() != {'ready': True}:
                    raise ValueError('Prediction worker did not initialize')
                yield predict
            finally:
                selector.close()
                try:
                    process.stdin.write(b'{"op":"close"}\n')
                    process.stdin.flush()
                    process.wait(timeout=1)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait(timeout=5)
                for pipe in (process.stdin, process.stdout):
                    try:
                        pipe.close()
                    except OSError:
                        pass
                if process.returncode:
                    stderr.flush()
                    with (Path(temporary) / 'stderr.log').open('rb') as log:
                        log.seek(max(0, os.fstat(log.fileno()).st_size - 3000))
                        print(log.read(3000).decode(errors='replace'), file=sys.stderr)
