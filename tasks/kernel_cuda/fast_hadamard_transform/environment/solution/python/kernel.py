"""Deterministic FP32-accumulate FHT starter; agents may replace the kernel."""
from __future__ import annotations
import math
import torch

def _fwht(x: torch.Tensor) -> torch.Tensor:
    y = x.float(); n = y.shape[-1]; step = 1
    while step < n:
        z = y.reshape(*y.shape[:-1], -1, 2, step)
        a, b = z[..., 0, :].clone(), z[..., 1, :].clone()
        z[..., 0, :] = a + b; z[..., 1, :] = a - b; step *= 2
    return y

_H28_ROWS = (
    "+------++----++-+--+-+--++--",
    "-+-----+++-----+-+--+-+--++-",
    "--+-----+++---+-+-+----+--++",
    "---+-----+++---+-+-+-+--+--+",
    "----+-----+++---+-+-+++--+--",
    "-----+-----++++--+-+--++--+-",
    "------++----++-+--+-+--++--+",
    "--++++-+-------++--+++-+--+-",
    "---++++-+-----+-++--+-+-+--+",
    "+---+++--+----++-++--+-+-+--",
    "++---++---+----++-++--+-+-+-",
    "+++---+----+----++-++--+-+-+",
    "++++--------+-+--++-++--+-+-",
    "-++++--------+++--++--+--+-+",
    "-+-++-++--++--+--------++++-",
    "+-+-++--+--++--+--------++++",
    "-+-+-++--+--++--+----+---+++",
    "+-+-+-++--+--+---+---++---++",
    "++-+-+-++--+------+--+++---+",
    "-++-+-+-++--+------+-++++---",
    "+-++-+---++--+------+-++++--",
    "-++--++-+-++-+++----++------",
    "+-++--++-+-++-+++-----+-----",
    "++-++---+-+-++-+++-----+----",
    "-++-++-+-+-+-+--+++-----+---",
    "--++-++++-+-+----+++-----+--",
    "+--++-+-++-+-+----+++-----+-",
    "++--++-+-++-+-+----++------+",
)
_H28_CACHE = {}

def _h28(device):
    key = (device.type, device.index)
    if key not in _H28_CACHE:
        # Dao-AILab fast-hadamard-transform had_28_will, commit
        # e7706faf8d1c3b9f241e36860640ad1dac644ede.
        _H28_CACHE[key] = torch.tensor(
            [[1.0 if char == "+" else -1.0 for char in row] for row in _H28_ROWS],
            dtype=torch.float32,
            device=device,
        )
    return _H28_CACHE[key]

@torch.no_grad()
def run(x):
    d = x.shape[-1]
    assert d in (4096, 8192, 16384, 32768, 7168, 14336, 28672)
    if d & (d - 1) == 0:
        y = _fwht(x)
    else:
        n = d // 28
        y = _fwht(x.float().reshape(*x.shape[:-1], 28, n))
        y = torch.matmul(y.transpose(-1, -2), _h28(x.device).transpose(0, 1)).transpose(-1, -2)
        y = y.reshape(*y.shape[:-2], d)
    return (y / math.sqrt(float(d))).to(torch.bfloat16),
