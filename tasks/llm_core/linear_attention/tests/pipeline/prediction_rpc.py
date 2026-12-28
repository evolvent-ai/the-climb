"""Task-local bounded prediction RPC, always inside the shared candidate jail."""
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import selectors
import shutil
import stat
import subprocess
import sys
import tempfile
import time

from .kernel_seed import copy_seed


def worker_environment(run_dir, source_dir, task):
    """One configuration source for scoring, causal audits and state probes.

    All phases use the same completed training metadata, also included in the
    read-only checkpoint view. Score/state validate its agreement with the
    checkpoint config before any worker starts. Historical missing backends
    use 0 in both records.
    """
    backend = '0'
    if task == 'linear_attention':
        metadata = json.loads((Path(run_dir) / 'meta.json').read_text())
        if type(metadata) is not dict or type(metadata.get('config')) is not dict:
            raise ValueError('Invalid prediction configuration')
        backend = str(metadata['config'].get('fla_tilelang', '0')).strip()
        if backend not in ('0', '1'):
            raise ValueError('Invalid FLA backend declaration')
    return dict(PATH='/usr/local/bin:/usr/bin:/bin', HOME='/tmp', PYTHONPATH=source_dir,
                OMP_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
                HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                PYTHONDONTWRITEBYTECODE='1', FLA_TILELANG=backend,
                TRITON_CACHE_DIR='/output/.triton',
                TILELANG_CACHE_DIR='/output/.tilelang',
                TVM_CACHE_DIR='/output/.tvm',
                TORCHINDUCTOR_CACHE_DIR='/output/.inductor',
                XDG_CACHE_HOME='/output/.cache',
                PYTORCH_ALLOC_CONF='expandable_segments:True')


_CACHE_SUBDIRS = ('.tilelang', '.tvm', '.inductor', '.triton', '.cache')
_MAX_WARMUP_CACHE_BYTES = 512 * 1024 * 1024


def _snapshot_cache_dirs(
    src_exchange: Path,
    dst_root: Path,
    *,
    exclude_triton_files: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Copy bounded regular cache files from a synthetic-only warmup exchange.

    Files already provided by ``kernel_seed`` under ``.triton/`` are excluded so
    each worker copies them only once via ``copy_seed`` and newly compiled
    candidate kernels (Triton/TileLang/TVM/Inductor) never compete with the
    pre-seeded library cache for ``_MAX_WARMUP_CACHE_BYTES``.
    """
    total = 0
    for sub in _CACHE_SUBDIRS:
        src_dir = src_exchange / sub
        if not src_dir.exists() or src_dir.is_symlink() or not src_dir.is_dir():
            continue
        for root, dirs, files in os.walk(src_dir, followlinks=False):
            rel_root = Path(root).relative_to(src_exchange)
            # Prune symlinked directories
            dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
            for fname in files:
                fpath = Path(root) / fname
                if sub == '.triton' and exclude_triton_files:
                    rel_triton = str(fpath.relative_to(src_dir))
                    if rel_triton in exclude_triton_files:
                        continue
                try:
                    st = fpath.lstat()
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if total + st.st_size > _MAX_WARMUP_CACHE_BYTES:
                    return
                target = dst_root / rel_root / fname
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(fpath, target)
                total += st.st_size


def _copy_warmup_cache(warmup_cache: Path, exchange: Path) -> None:
    """Copy parent-owned synthetic warmup caches into a fresh worker exchange."""
    for sub in _CACHE_SUBDIRS:
        src = warmup_cache / sub
        if not src.is_dir():
            continue
        dst = exchange / sub
        shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=False)


@contextmanager
def synthetic_compile_cache(executor, *, python, worker, source_dir, checkpoint_dir,
                            env, task, deadline, wall, kernel_seed):
    """Pre-compile candidate kernels once on fixed synthetic tokens (zero eval data).

    Prevents non-seeded shapes (e.g. GDN / TileLang / custom KDA geometries) from
    paying 15x cold-compile penalties across disposable scoring and causal-audit
    workers while preserving strict isolation: this warmup worker never sees any
    hidden evaluation token, and subsequent workers never share writable state.
    """
    import torch

    with tempfile.TemporaryDirectory(prefix='task_warmup_cache_') as cache_tmp:
        cache_root = Path(cache_tmp)
        with prediction_worker(executor, python=python, worker=worker,
                               source_dir=source_dir, checkpoint_dir=checkpoint_dir,
                               env=env, task=task, deadline=deadline, wall=wall,
                               kernel_seed=kernel_seed,
                               capture_cache_to=cache_root) as predict:
            dummy_full = (torch.arange(16 * 2048, dtype=torch.long) % 49152).view(16, 2048)
            predict(dummy_full)
            dummy_short = dummy_full[:, :512].contiguous()
            predict(dummy_short)
        yield cache_root


def stage_prediction_helpers(source_dir, task):
    """Install the same helpers for scoring and state probes, reusing equal files.

    File timestamps are not a security boundary. The state comparison is
    bound to an actual scored response retained only in the parent.
    """
    names = ('prediction_worker',)
    if task == 'linear_attention':
        names = ('state_worker', 'state_codec', 'prediction_worker')
    for name in names:
        source = Path(__file__).with_name(f'{name}.py')
        destination = Path(source_dir) / f'_task_{name}.py'
        if destination.exists() or destination.is_symlink():
            if not stat.S_ISREG(destination.lstat().st_mode):
                raise ValueError('Invalid prediction helper file')
            fd = os.open(destination, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, 'rb') as existing:
                same = existing.read(source.stat().st_size + 1) == source.read_bytes()
            if same:
                continue
        shutil.copyfile(source, destination)
        destination.chmod(0o644)
    return Path(source_dir) / '_task_prediction_worker.py'


@contextmanager
def prediction_worker(executor, *, python, worker, source_dir, checkpoint_dir, env,
                      task, deadline, wall, kernel_seed,
                      warmup_cache=None, capture_cache_to=None):
    """Yield predict(tokens); every entry owns a new process and writable tree.

    The scoring worker and audit workers use this identical entrypoint. No
    request field, command-line flag or environment variable identifies probes.
    Only the checkpoint and source are shared, both mounted read-only.
    """
    import torch

    with tempfile.TemporaryDirectory(prefix='task_prediction_') as temporary:
        exchange = Path(temporary) / 'exchange'
        exchange.mkdir()
        copy_seed(kernel_seed, exchange)
        if warmup_cache is not None:
            _copy_warmup_cache(Path(warmup_cache), exchange)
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

            body_completed = False
            try:
                selector.register(process.stdout, selectors.EVENT_READ)
                if receive() != {'ready': True}:
                    raise ValueError('Prediction worker did not initialize')
                yield predict
                body_completed = True
            finally:
                selector.close()
                close_timeout = min(15.0, max(2.0, deadline - time.monotonic()))
                try:
                    process.stdin.write(b'{"op":"close"}\n')
                    process.stdin.flush()
                    process.stdin.close()
                    process.wait(timeout=close_timeout)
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
                # Preserve synthetic warmup caches whenever all warmup RPC calls
                # completed cleanly, even if CUDA/Triton/TileLang teardown
                # exceeded close_timeout and required SIGKILL after the worker
                # was quiescent.
                if capture_cache_to is not None and body_completed:
                    seeded_files = set(kernel_seed[1].keys()) if kernel_seed else set()
                    _snapshot_cache_dirs(
                        exchange,
                        Path(capture_cache_to),
                        exclude_triton_files=seeded_files,
                    )
