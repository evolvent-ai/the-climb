"""Trusted checkpoint capture and tensor-budget normalization.

No candidate module is imported. The budget counts every stored tensor, including
frozen parameters and buffers; only exact target embedding/head copies are exempt.
This is a serialized-weight boundary, not an audit of arbitrary Python's runtime
computations. Training teacher isolation separately prevents copying its decoder.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import struct

PARAM_CAP = 170_000_000
BYTE_CAP = 2 * PARAM_CAP
CONFIG_LIMIT = 65_536
HEADER_LIMIT = 1_048_576
RAW_LIMIT = 4_000_000_000
EXEMPT = {'embed_tokens.weight': 'model.embed_tokens.weight', 'lm_head.weight': 'lm_head.weight'}
DTYPE_BYTES = {'BOOL': 1, 'I8': 1, 'U8': 1, 'I16': 2, 'U16': 2, 'I32': 4,
               'U32': 4, 'I64': 8, 'U64': 8, 'F16': 2, 'BF16': 2, 'F32': 4}


class CheckpointError(ValueError):
    pass


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointError('duplicate JSON key')
        result[key] = value
    return result


def capture_checkpoint(checkpoint, destination):
    """Capture bounded stable regular files once; optimizer state never crosses.

    step_latest is the trainer's legitimate directory symlink, resolved by the
    caller. Each actual checkpoint file is opened without following links.
    """
    destination = Path(destination)
    destination.mkdir()
    directory = os.open(checkpoint, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        names = sorted(name for name in os.listdir(directory)
                       if name == 'config.json' or name.endswith('.safetensors'))
        if 'config.json' not in names or not 2 <= len(names) <= 33:
            raise CheckpointError('checkpoint requires config and bounded safetensors shards')
        total, hashes = 0, {}
        for name in names:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, 'rb') as source:
                before = os.fstat(source.fileno())
                limit = CONFIG_LIMIT if name == 'config.json' else RAW_LIMIT - total
                if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= limit:
                    raise CheckpointError('invalid checkpoint file type/size')
                digest, copied = hashlib.sha256(), 0
                with (destination / name).open('wb') as output:
                    while chunk := source.read(min(1 << 20, limit + 1 - copied)):
                        copied += len(chunk)
                        if copied > limit:
                            raise CheckpointError('checkpoint grew during capture')
                        digest.update(chunk)
                        output.write(chunk)
                after = os.fstat(source.fileno())
                current = os.stat(name, dir_fd=directory, follow_symlinks=False)
                identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                if copied != before.st_size or identity(before) != identity(after) or identity(after) != identity(current):
                    raise CheckpointError('checkpoint changed during capture')
                hashes[name] = digest.hexdigest()
                total += copied
                if total > RAW_LIMIT:
                    raise CheckpointError('checkpoint exceeds byte bound')
        return {'bytes': total, 'sha256': hashes}
    finally:
        os.close(directory)


def _tensor_header(path):
    with path.open('rb') as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise CheckpointError('missing safetensors header')
        size, = struct.unpack('<Q', prefix)
        if not 0 < size <= HEADER_LIMIT:
            raise CheckpointError('safetensors header outside bound')
        try:
            header = json.loads(stream.read(size), object_pairs_hook=_unique_object)
        except (ValueError, UnicodeError) as exc:
            raise CheckpointError('invalid safetensors header') from exc
    if not isinstance(header, dict):
        raise CheckpointError('invalid safetensors header object')
    header.pop('__metadata__', None)  # never carried into canonical output
    if not header or len(header) > 4096:
        raise CheckpointError('tensor count outside bound')
    intervals = []
    for key, item in header.items():
        if not isinstance(key, str) or not key or len(key) > 512 or not isinstance(item, dict):
            raise CheckpointError('invalid tensor entry')
        if set(item) != {'dtype', 'shape', 'data_offsets'} or item['dtype'] not in DTYPE_BYTES:
            raise CheckpointError('unsupported tensor dtype/schema')
        shape, offsets = item['shape'], item['data_offsets']
        if (not isinstance(shape, list) or len(shape) > 8
                or any(type(n) is not int or not 0 <= n <= 2**31 for n in shape)):
            raise CheckpointError('invalid tensor shape')
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int or n < 0 for n in offsets)):
            raise CheckpointError('invalid tensor offsets')
        elements = math.prod(shape)
        if offsets[1] - offsets[0] != elements * DTYPE_BYTES[item['dtype']]:
            raise CheckpointError('tensor storage disagrees with shape')
        intervals.append(tuple(offsets))
    cursor = 0
    for start, end in sorted(intervals):
        if start != cursor:
            raise CheckpointError('overlapping or noncontiguous tensor data')
        cursor = end
    if path.stat().st_size != 8 + size + cursor:
        raise CheckpointError('trailing or missing safetensors data')
    return header


def target_embeddings(target_dir):
    from safetensors import safe_open
    result = {}
    for path in sorted(Path(target_dir).glob('*.safetensors')):
        with safe_open(path, framework='pt', device='cpu') as reader:
            for key, target_key in EXEMPT.items():
                if target_key in reader.keys():
                    if key in result:
                        raise CheckpointError('duplicate trusted target embedding')
                    result[key] = reader.get_tensor(target_key)
    if set(result) != set(EXEMPT):
        raise CheckpointError('trusted target embedding/head missing')
    return result


def build_public_assets(target_dir, destination):
    """Only these explicitly named public files and two tensors enter training."""
    from safetensors.torch import save_file
    destination = Path(destination)
    destination.mkdir()
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                 'added_tokens.json', 'vocab.json', 'merges.txt'):
        source = Path(target_dir) / name
        if source.is_file():
            shutil.copyfile(source, destination / name)
    save_file(target_embeddings(target_dir), destination / 'embedding_head.safetensors')
    destination.chmod(0o755)
    for path in destination.iterdir():
        path.chmod(0o644)


def normalize_checkpoint(captured, destination, target_dir, *, param_cap=PARAM_CAP, byte_cap=BYTE_CAP):
    import torch
    from safetensors import SafetensorError, safe_open
    from safetensors.torch import save_file
    captured, destination = Path(captured), Path(destination)
    try:
        config_bytes = (captured / 'config.json').read_bytes()
        if not 0 < len(config_bytes) <= CONFIG_LIMIT:
            raise CheckpointError('config outside byte bound')
        config = json.loads(config_bytes, object_pairs_hook=_unique_object,
                            parse_constant=lambda _: (_ for _ in ()).throw(CheckpointError('nonfinite config')))
        if not isinstance(config, dict):
            raise CheckpointError('config must be an object')
        headers, seen, elements, canonical_bytes = {}, set(), 0, 0
        for path in sorted(captured.glob('*.safetensors')):
            header = _tensor_header(path)
            for key, item in header.items():
                if key in seen:
                    raise CheckpointError('duplicate tensor across shards')
                seen.add(key)
                if key not in EXEMPT:
                    count = math.prod(item['shape'])
                    elements += count
                    canonical_bytes += count * (2 if item['dtype'] in ('BF16', 'F16', 'F32') else DTYPE_BYTES[item['dtype']])
            headers[path] = header
        if elements > param_cap or canonical_bytes > byte_cap:
            raise CheckpointError('non-exempt checkpoint weights exceed inference budget')
        if not set(EXEMPT) <= seen:
            raise CheckpointError('frozen embedding/head missing')
        trusted = target_embeddings(target_dir)
        tensors = {}
        for path, header in headers.items():
            with safe_open(path, framework='pt', device='cpu') as reader:
                for key in header:
                    tensor = reader.get_tensor(key)
                    if key in EXEMPT:
                        reference = trusted[key]
                        if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32) or tensor.shape != reference.shape:
                            raise CheckpointError('invalid frozen embedding/head geometry')
                        expected = reference.to(tensor.dtype)
                        if not torch.equal(tensor.view(torch.uint8), expected.view(torch.uint8)):
                            raise CheckpointError('frozen embedding/head differs from trusted target')
                        # Use trusted bytes after verification; candidate tensor storage
                        # never becomes an unmetered embedding payload.
                        tensor = reference.to(torch.bfloat16)
                    elif tensor.is_floating_point():
                        if not bool(torch.isfinite(tensor).all()):
                            raise CheckpointError('nonfinite checkpoint weights')
                        tensor = tensor.to(torch.bfloat16)
                        if not bool(torch.isfinite(tensor).all()):
                            raise CheckpointError('checkpoint overflows inference precision')
                    tensors[key] = tensor.contiguous()
        destination.mkdir()
        (destination / 'config.json').write_text(json.dumps(config, allow_nan=False, separators=(',', ':')))
        save_file(tensors, destination / 'model.safetensors', metadata={'format': 'pt'})
        destination.chmod(0o755)
        for path in destination.iterdir():
            path.chmod(0o644)
        return {'non_exempt_elements': elements, 'non_exempt_bytes': canonical_bytes,
                'tensor_count': len(seen), 'exemptions': sorted(EXEMPT),
                'model_sha256': _sha256(destination / 'model.safetensors')}
    except (OSError, ValueError, TypeError, RuntimeError, OverflowError, SafetensorError) as exc:
        if isinstance(exc, CheckpointError):
            raise
        raise CheckpointError(str(exc)) from exc


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()
