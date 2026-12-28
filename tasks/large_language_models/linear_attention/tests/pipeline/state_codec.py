"""Bounded, non-executable recurrent-state wire format.

The entire canonical encoding (metadata and tensor bytes) counts against the
per-layer cap. No pickle, imports named by the payload, aliases, views or object
methods cross this boundary. Only the pinned FLA Cache gets a named adapter;
the grader represents it as inert attributes and never imports FLA.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import math
import struct

import torch


STATE_CAP_BYTES = 512 * 1024
MAX_DEPTH = 16
MAX_NODES = 8192
_DTYPES = {name: getattr(torch, name) for name in (
    'bool', 'uint8', 'int8', 'int16', 'int32', 'int64',
    'float16', 'bfloat16', 'float32', 'float64', 'complex64', 'complex128')}


@dataclass
class CacheAttributes:
    """Trusted inert representation, never a candidate-defined class."""
    attributes: dict


def encode(value, cap_bytes=STATE_CAP_BYTES):
    chunks = []
    payload_size = 0
    nodes = 0
    active = set()

    def walk(obj, depth):
        nonlocal nodes, payload_size
        nodes += 1
        if depth > MAX_DEPTH or nodes > MAX_NODES:
            raise ValueError('State tree exceeds depth/node limit')
        kind = type(obj)
        if obj is None:
            return ['none']
        if kind is bool:
            return ['bool', obj]
        if kind is int:
            if obj.bit_length() > cap_bytes * 4:
                raise ValueError('Oversized state integer')
            return ['int', hex(obj)]
        if kind is float:
            if not math.isfinite(obj):
                raise ValueError('Nonfinite state scalar')
            return ['float', obj]
        if kind is str:
            if len(obj) > cap_bytes:
                raise ValueError('Oversized state string')
            return ['str', obj]
        if kind is bytes:
            if len(obj) > cap_bytes:
                raise ValueError('Oversized state bytes')
            return ['bytes', base64.b64encode(obj).decode('ascii')]
        if kind is torch.Tensor:
            dtype = str(obj.dtype).removeprefix('torch.')
            size = obj.numel() * obj.element_size()
            if (obj.layout != torch.strided or dtype not in _DTYPES
                    or obj.ndim > 8 or payload_size + size > cap_bytes):
                raise ValueError('Unsupported or oversized state tensor')
            if not torch.isfinite(obj).all():
                raise ValueError('Nonfinite state tensor')
            # Transfer the logical values, never an oversized backing storage.
            raw = obj.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            node = ['tensor', dtype, list(obj.shape), payload_size, size]
            chunks.append(raw)
            payload_size += size
            return node
        if id(obj) in active:
            raise ValueError('Cyclic state tree')
        active.add(id(obj))
        try:
            if kind in (list, tuple):
                if len(obj) > MAX_NODES:
                    raise ValueError('Oversized state container')
                return ['list' if kind is list else 'tuple', [walk(v, depth + 1) for v in obj]]
            if kind is dict:
                if len(obj) > MAX_NODES or any(type(k) not in (str, int) for k in obj):
                    raise ValueError('State dictionaries need string/integer keys')
                return ['dict', [[walk(k, depth + 1), walk(v, depth + 1)] for k, v in obj.items()]]
            if kind is CacheAttributes:
                return ['fla_cache', walk(obj.attributes, depth + 1)]
            # FLA's runtime object also owns classes, devices and HF wrapper
            # layers. Only its documented recurrent contents and per-layer
            # positions are transferable, not those runtime objects.
            if kind.__module__ == 'fla.models.utils' and kind.__name__ == 'Cache':
                attributes = dict(states=list(obj.to_legacy_cache()),
                                  seen_tokens=[int(obj.get_seq_length(i)) for i in range(len(obj))])
                return ['fla_cache', walk(attributes, depth + 1)]
            raise ValueError(f'Unsupported state type: {kind.__name__}')
        finally:
            active.remove(id(obj))

    header = json.dumps(walk(value, 0), separators=(',', ':'), ensure_ascii=True,
                        allow_nan=False).encode('ascii')
    if 4 + len(header) + payload_size > cap_bytes:
        raise ValueError('Serialized layer state exceeds byte cap')
    return struct.pack('!I', len(header)) + header + b''.join(chunks)


def decode(encoded, cap_bytes=STATE_CAP_BYTES, *, restore_cache=False, device='cpu'):
    if type(encoded) is not bytes or not 4 <= len(encoded) <= cap_bytes:
        raise ValueError('Invalid state payload length')
    header_size, = struct.unpack('!I', encoded[:4])
    if not 0 < header_size <= len(encoded) - 4:
        raise ValueError('Invalid state header length')
    header = encoded[4:4 + header_size]
    # Bound nesting before the JSON parser, including adversarial descriptors.
    nesting, quoted, escaped = 0, False, False
    for byte in header:
        if quoted:
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                quoted = False
        elif byte == 34:
            quoted = True
        elif byte in (91, 123):
            nesting += 1
            if nesting > 3 * MAX_DEPTH + 8:
                raise ValueError('State header too deep')
        elif byte in (93, 125):
            nesting -= 1
    tree = json.loads(header)
    raw = encoded[4 + header_size:]
    offset = 0
    nodes = 0

    def walk(node, depth):
        nonlocal nodes, offset
        nodes += 1
        if depth > MAX_DEPTH or nodes > MAX_NODES:
            raise ValueError('State tree exceeds depth/node limit')
        if type(node) is not list or not node or type(node[0]) is not str:
            raise ValueError('Invalid state node')
        tag = node[0]
        if tag == 'none' and len(node) == 1:
            return None
        if len(node) == 2:
            value = node[1]
            if tag == 'bool' and type(value) is bool:
                return value
            if tag == 'int' and type(value) is str:
                number = int(value, 16)
                if hex(number) != value:
                    raise ValueError('Noncanonical state integer')
                return number
            if tag == 'float' and type(value) is float and math.isfinite(value):
                return value
            if tag == 'str' and type(value) is str:
                return value
            if tag == 'bytes' and type(value) is str:
                return base64.b64decode(value, validate=True)
            if tag in ('list', 'tuple') and type(value) is list:
                items = [walk(v, depth + 1) for v in value]
                return items if tag == 'list' else tuple(items)
            if tag == 'dict' and type(value) is list:
                result = {}
                for pair in value:
                    if type(pair) is not list or len(pair) != 2:
                        raise ValueError('Invalid state dictionary entry')
                    key = walk(pair[0], depth + 1)
                    if type(key) not in (str, int) or key in result:
                        raise ValueError('Invalid or duplicate state dictionary key')
                    result[key] = walk(pair[1], depth + 1)
                return result
            if tag == 'fla_cache':
                attributes = walk(value, depth + 1)
                if (type(attributes) is not dict or set(attributes) != {'states', 'seen_tokens'}
                        or type(attributes['states']) is not list
                        or type(attributes['seen_tokens']) is not list
                        or len(attributes['states']) != len(attributes['seen_tokens'])
                        or any(type(s) is not dict for s in attributes['states'])
                        or any(type(n) is not int or n < 0 for n in attributes['seen_tokens'])):
                    raise ValueError('Invalid FLA cache attributes')
                if restore_cache:
                    from fla.models.utils import Cache
                    cache = Cache.from_legacy_cache(attributes['states'])
                    for layer, seen in zip(cache.layers, attributes['seen_tokens']):
                        layer._seen_tokens = seen
                    return cache
                return CacheAttributes(attributes)
        if tag == 'tensor' and len(node) == 5:
            _, dtype, shape, start, size = node
            if (type(dtype) is not str or dtype not in _DTYPES or type(shape) is not list
                    or len(shape) > 8 or any(type(n) is not int or not 0 <= n <= cap_bytes for n in shape)
                    or type(start) is not int or type(size) is not int or start != offset):
                raise ValueError('Invalid state tensor metadata')
            elements = math.prod(shape)
            element_size = torch.empty((), dtype=_DTYPES[dtype]).element_size()
            if size != elements * element_size or not 0 <= size <= len(raw) - offset:
                raise ValueError('Invalid state tensor length')
            if size:
                tensor = torch.frombuffer(bytearray(raw[offset:offset + size]), dtype=_DTYPES[dtype]).reshape(shape)
            else:
                tensor = torch.empty(shape, dtype=_DTYPES[dtype])
            offset += size
            if not torch.isfinite(tensor).all():
                raise ValueError('Nonfinite state tensor')
            return tensor.to(device)
        raise ValueError('Unsupported state descriptor')

    result = walk(tree, 0)
    if offset != len(raw):
        raise ValueError('Unreferenced state tensor bytes')
    return result
