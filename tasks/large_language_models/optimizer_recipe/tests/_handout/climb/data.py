"""Fixed-order packed-token data pipeline.

Training data is a set of uint16 shards forming one virtual token stream.
The stream is consumed strictly in order: window i covers tokens
[i*T, i*T + T + 1) (the +1 is the target lookahead). The mapping from
(step, accum_idx, rank, micro_slot) -> window index is a pure function, so
every run — any topology, any seed — sees exactly the same tokens in the
same order. Seeds only change initialization.
"""
import json
import os
import glob
import hashlib
import numpy as np
import torch


class TokenStream:
    def __init__(self, path):
        """path: directory of *.bin uint16 shards (sorted) or a single .bin file."""
        if os.path.isdir(path):
            self.files = sorted(glob.glob(os.path.join(path, "*.bin")))
        else:
            self.files = [path]
        assert self.files, f"no shards at {path}"
        self.maps = [np.memmap(f, dtype=np.uint16, mode="r") for f in self.files]
        self.sizes = np.array([m.shape[0] for m in self.maps], dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.sizes)])
        self.total = int(self.offsets[-1])

    def span(self, start: int, end: int) -> np.ndarray:
        """Tokens [start, end), stitching across shard boundaries."""
        out = np.empty(end - start, dtype=np.uint16)
        pos = start
        while pos < end:
            fi = int(np.searchsorted(self.offsets, pos, side="right") - 1)
            lo = pos - self.offsets[fi]
            hi = min(int(self.sizes[fi]), lo + (end - pos))
            out[pos - start: pos - start + hi - lo] = self.maps[fi][lo:hi]
            pos += hi - lo
        return out


def _validate_geometry(seq_len: int, batch: int, world: int, rank: int):
    for name, value in (("seq_len", seq_len), ("batch", batch), ("world", world)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(rank) is not int or not 0 <= rank < world:
        raise ValueError("rank must satisfy 0 <= rank < world")


class FixedOrderBatches:
    def __init__(self, stream: TokenStream, seq_len: int, micro_batch: int,
                 grad_accum: int, world: int, rank: int):
        _validate_geometry(seq_len, micro_batch, world, rank)
        if type(grad_accum) is not int or grad_accum <= 0:
            raise ValueError("grad_accum must be a positive integer")
        self.s = stream
        self.T = seq_len
        self.micro = micro_batch
        self.accum = grad_accum
        self.world = world
        self.rank = rank
        self.per_step = micro_batch * grad_accum * world
        self.n_windows = (stream.total - 1) // seq_len
        self.max_steps = self.n_windows // self.per_step

    def get(self, step: int, accum_idx: int, device) -> tuple:
        base = step * self.per_step + accum_idx * (self.world * self.micro) + self.rank * self.micro
        xs, ys = [], []
        for i in range(self.micro):
            w = base + i
            span = self.s.span(w * self.T, w * self.T + self.T + 1).astype(np.int64)
            xs.append(span[:-1])
            ys.append(span[1:])
        x = torch.from_numpy(np.stack(xs)).to(device, non_blocking=True)
        y = torch.from_numpy(np.stack(ys)).to(device, non_blocking=True)
        return x, y


def eval_windows(stream: TokenStream, seq_len: int, batch: int, world: int = 1, rank: int = 0):
    """Yield (x, y) covering every token of the stream exactly once (except
    global position 0). Windows are strided by seq_len with a +1 lookahead."""
    _validate_geometry(seq_len, batch, world, rank)
    n_windows = (stream.total - 1 + seq_len - 1) // seq_len
    idxs = range(rank, n_windows, world)
    buf_x, buf_y = [], []
    for w in idxs:
        start = w * seq_len
        end = min(start + seq_len + 1, stream.total)
        span = stream.span(start, end).astype(np.int64)
        x = np.full(seq_len, 0, dtype=np.int64)
        y = np.full(seq_len, -1, dtype=np.int64)   # -1 = ignore
        n = end - start - 1
        x[:n] = span[:-1]
        y[:n] = span[1:]
        buf_x.append(x)
        buf_y.append(y)
        if len(buf_x) == batch:
            yield torch.from_numpy(np.stack(buf_x)), torch.from_numpy(np.stack(buf_y))
            buf_x, buf_y = [], []
    if buf_x:
        yield torch.from_numpy(np.stack(buf_x)), torch.from_numpy(np.stack(buf_y))


def load_meta(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
