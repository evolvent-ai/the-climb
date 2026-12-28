"""Bounded JSON/safetensors messages; never deserialize Python objects."""
import json
import struct

import torch
from safetensors.torch import load, save

HEADER_LIMIT = 131072
TENSOR_LIMIT = 128 * 1024 * 1024


def _read(stream, size):
    chunks = []
    while size:
        chunk = stream.read(size)
        if not chunk:
            raise EOFError('candidate protocol ended')
        chunks.append(chunk)
        size -= len(chunk)
    return b''.join(chunks)


def send(stream, value):
    tensors = {}

    def encode(item):
        if isinstance(item, torch.Tensor):
            key = str(len(tensors))
            tensors[key] = item.detach().to('cpu').contiguous()
            return {'__tensor__': key}
        if isinstance(item, dict):
            return {key: encode(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [encode(val) for val in item]
        if item is None or isinstance(item, (str, int, float, bool)):
            return item
        raise TypeError(type(item).__name__)

    header = json.dumps(encode(value), allow_nan=False, separators=(',', ':')).encode()
    payload = save(tensors) if tensors else b''
    if len(header) > HEADER_LIMIT or len(payload) > TENSOR_LIMIT:
        raise ValueError('oversized candidate protocol message')
    stream.write(struct.pack('<QQ', len(header), len(payload)))
    stream.write(header)
    stream.write(payload)
    stream.flush()


def receive(stream, *, device='cpu', tensor_limit=TENSOR_LIMIT):
    header_size, tensor_size = struct.unpack('<QQ', _read(stream, 16))
    if not 0 < header_size <= HEADER_LIMIT or tensor_size > tensor_limit:
        raise ValueError('oversized candidate protocol message')
    header = json.loads(_read(stream, header_size))
    tensors = load(_read(stream, tensor_size)) if tensor_size else {}

    def decode(item):
        if isinstance(item, dict):
            if set(item) == {'__tensor__'}:
                return tensors[item['__tensor__']].to(device)
            return {key: decode(val) for key, val in item.items()}
        if isinstance(item, list):
            return [decode(val) for val in item]
        return item

    return decode(header)
