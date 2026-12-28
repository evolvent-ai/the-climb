"""Copy a pinned library-only kernel artifact into each disposable jail.

The artifact is built before evaluation from synthetic tensors and fixed FLA
layers. Its full file map and build inputs live in the trusted grader. Loading,
validation and copying happen inside the caller's existing inference deadline.
No candidate-written cache is ever read back into this artifact.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import stat


def file_hash(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def runtime_identity():
    """Inspect pinned packages as files; never import FLA in the parent."""
    import torch

    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'triton', 'flash-linear-attention', 'transformers')}
    site = Path(torch.__file__).parent.parent
    paths = set()
    for name in ('fla', 'triton'):
        paths.update(p for p in (site / name).rglob('*')
                     if p.is_file() and p.suffix in ('.py', '.so'))
    paths.update((site / 'torch/lib').glob('*.so'))
    return dict(versions=versions, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0),
                capability=list(torch.cuda.get_device_capability(0)),
                library_files={str(p.relative_to(site)): file_hash(p) for p in sorted(paths)})


def load_seed(tests_dir):
    runtime = Path(tests_dir) / 'runtime'
    manifest_bytes = (runtime / 'kernel_seed_manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest.get('schema') != 'task.linear_library_kernel_seed.v1'
            or manifest.get('runtime') != runtime_identity()
            or manifest.get('generator_sha256') != file_hash(runtime / 'kernel_seed_inputs.py')
            or manifest.get('shapes') != [[16, 2048], [16, 1024], [1, 2048], [1, 1024]]):
        raise ValueError('Kernel seed build/runtime identity mismatch')
    root = runtime / 'kernel_seed'
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise ValueError('Invalid kernel seed artifact directory')
    files = manifest['files']
    if type(files) is not dict or not files:
        raise ValueError('Missing kernel seed file manifest')
    actual = {}
    for path in root.rglob('*'):
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('Invalid kernel seed artifact file')
        actual[str(path.relative_to(root))] = path
    if set(actual) != set(files):
        raise ValueError('Kernel seed artifact file map mismatch')
    for name, path in actual.items():
        if file_hash(path) != files[name]:
            raise ValueError('Kernel seed artifact content mismatch')
    return root, files, hashlib.sha256(manifest_bytes).hexdigest()


def copy_seed(seed, exchange):
    root, files, _ = seed
    destination = Path(exchange) / '.triton'
    destination.mkdir()
    for name, expected in files.items():
        source = root / name
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if file_hash(target) != expected:
            raise ValueError('Kernel seed copy mismatch')
