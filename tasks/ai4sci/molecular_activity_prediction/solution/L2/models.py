"""Scratch Mamba, geometry/sequence fusion, and numerical B-spline KAN.

These are explicitly documented protocol adaptations, not pretrained replicas.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import features


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def selective_scan_reference(u, dt, a, b, c, d):
    """u/dt: B,D,L; a: D,N; b/c: B,L,N. No approximated recurrence."""
    hidden = u.new_zeros((u.shape[0], u.shape[1], a.shape[1]))
    output = []
    for t in range(u.shape[2]):
        delta = dt[:, :, t, None]
        hidden = torch.exp(delta * a[None]) * hidden + delta * b[:, t, None, :] * u[:, :, t, None]
        output.append((hidden * c[:, t, None, :]).sum(-1) + d * u[:, :, t])
    return torch.stack(output, dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * self.weight


class MambaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["width"]
        self.inner = width * config["expand"]
        self.rank = math.ceil(width / 32)
        self.states = config["state_dimension"]
        self.norm = RMSNorm(width)
        self.in_proj = nn.Linear(width, 2 * self.inner, bias=False)
        self.conv = nn.Conv1d(self.inner, self.inner, config["convolution_width"],
                              groups=self.inner, padding=config["convolution_width"] - 1, bias=True)
        self.x_proj = nn.Linear(self.inner, self.rank + 2 * self.states, bias=False)
        self.dt_proj = nn.Linear(self.rank, self.inner, bias=True)
        self.a_log = nn.Parameter(torch.arange(1, self.states + 1).float().log().repeat(self.inner, 1))
        self.d = nn.Parameter(torch.ones(self.inner))
        self.out_proj = nn.Linear(self.inner, width, bias=False)

    def forward(self, residual):
        x, gate = self.in_proj(self.norm(residual)).chunk(2, -1)
        u = F.silu(self.conv(x.transpose(1, 2))[:, :, :x.shape[1]])
        dt, b, c = self.x_proj(u.transpose(1, 2)).split((self.rank, self.states, self.states), -1)
        dt = F.softplus(self.dt_proj(dt)).transpose(1, 2)
        a = -self.a_log.exp()
        if u.is_cuda:
            from scan_triton import selective_scan
            y = selective_scan(u, dt, a, b, c, self.d)
        else:
            y = selective_scan_reference(u, dt, a, b, c, self.d)
        return residual + self.out_proj(y.transpose(1, 2) * F.silu(gate))


class MambaEncoder(nn.Module):
    def __init__(self, vocab_size, config):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, config["width"], padding_idx=0)
        self.layers = nn.ModuleList([MambaBlock(config) for _ in range(config["layers"])])
        self.norm = RMSNorm(config["width"])

    def forward(self, tokens):
        x = self.embedding(tokens)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class PairTransformerLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["width"]
        self.heads = config["heads"]
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, config["ffn_width"]), nn.GELU(), nn.Linear(config["ffn_width"], width))
        self.dropout = config["dropout"]
        self.attention_dropout = config["attention_dropout"]

    def forward(self, x, pair, allowed, mask):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(width // self.heads) + pair
        attention = torch.softmax(logits.masked_fill(~allowed[:, None], -torch.inf), dim=-1)
        attention = F.dropout(attention, self.attention_dropout, self.training)
        context = (attention @ v).transpose(1, 2).reshape(batch, length, width)
        x = x + F.dropout(self.project(context), self.dropout, self.training)
        x = x + F.dropout(self.ffn(self.norm2(x)), self.dropout, self.training)
        return x * mask[..., None], logits.masked_fill(~allowed[:, None], 0.)


class GeometryEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, radial = config["width"], config["radial_functions"]
        self.atom = nn.Embedding(120, width, padding_idx=0)
        self.charge, self.aromatic = nn.Embedding(9, width), nn.Embedding(2, width)
        self.pair_scale = nn.Embedding(120 * 120, 1)
        self.pair_shift = nn.Embedding(120 * 120, 1)
        nn.init.ones_(self.pair_scale.weight)
        nn.init.zeros_(self.pair_shift.weight)
        self.centers = nn.Parameter(torch.empty(radial).uniform_(0, 3))
        self.log_widths = nn.Parameter(torch.empty(radial).uniform_(0, 3).clamp_min(.1).log())
        self.radial_projection = nn.Sequential(nn.Linear(radial, radial), nn.GELU(), nn.Linear(radial, config["heads"]))
        self.input_norm, self.final_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.layers = nn.ModuleList([PairTransformerLayer(config) for _ in range(config["layers"])])
        self.dropout = config["dropout"]

    def forward(self, batch):
        z, mask = batch["atomic_number"], batch["atom_mask"]
        xyz = batch["coordinates"]
        distance = torch.linalg.vector_norm(xyz[:, :, None] - xyz[:, None, :], dim=-1)
        # No fabricated separation for disconnected components; attention is local
        # to each fragment, then every real atom contributes to molecular pooling.
        component = batch["component"]
        allowed = (component[:, :, None] == component[:, None, :]) & mask[:, :, None] & mask[:, None, :]
        allowed = allowed | torch.eye(z.shape[1], device=z.device, dtype=torch.bool)[None]
        pair_id = z[:, :, None] * 120 + z[:, None, :]
        adjusted = distance[..., None] * self.pair_scale(pair_id) + self.pair_shift(pair_id)
        width = self.log_widths.exp().clamp_min(1e-4)
        radial = torch.exp(-.5 * ((adjusted - self.centers) / width).square()) / (math.sqrt(2 * math.pi) * width)
        pair = self.radial_projection(radial).permute(0, 3, 1, 2)
        x = self.input_norm(self.atom(z) + self.charge(batch["charge"]) + self.aromatic(batch["aromatic"]))
        x = F.dropout(x, self.dropout, self.training) * mask[..., None]
        for layer in self.layers:
            x, pair = layer(x, pair, allowed, mask)
        return self.final_norm(x) * mask[..., None]


def masked_mean(x, mask):
    return (x * mask[..., None]).sum(1) / mask.sum(1).clamp_min(1)[:, None]


class SplineLayer(nn.Module):
    """Each edge is a SiLU base plus a trainable cubic B-spline."""
    def __init__(self, inputs, outputs, grid, degree, low, high):
        super().__init__()
        self.degree = degree
        step = (high - low) / grid
        knots = low + torch.arange(-degree, grid + degree + 1, dtype=torch.float64) * step
        self.register_buffer("knots", knots.repeat(inputs, 1))
        self.base = nn.Parameter(torch.empty(outputs, inputs, dtype=torch.float64))
        nn.init.uniform_(self.base, -1 / math.sqrt(inputs), 1 / math.sqrt(inputs))
        self.coefficients = nn.Parameter(torch.empty(outputs, inputs, grid + degree, dtype=torch.float64))
        nn.init.normal_(self.coefficients, std=.1 / (grid * math.sqrt(inputs)))
        self.bias = nn.Parameter(torch.zeros(outputs, dtype=torch.float64))

    def basis(self, x):
        z = x[..., None]
        knots = self.knots
        basis = ((z >= knots[:, :-1]) & (z < knots[:, 1:])).to(x.dtype)
        for degree in range(1, self.degree + 1):
            left = (z - knots[:, :-(degree + 1)]) / (knots[:, degree:-1] - knots[:, :-(degree + 1)])
            right = (knots[:, degree + 1:] - z) / (knots[:, degree + 1:] - knots[:, 1:-degree])
            basis = left * basis[:, :, :-1] + right * basis[:, :, 1:]
        return basis

    def forward(self, x):
        return F.linear(F.silu(x), self.base) + F.linear(self.basis(x).flatten(1), self.coefficients.flatten(1)) + self.bias

    def regularization(self, entropy_weight):
        magnitude = self.base.abs() + self.coefficients.abs().mean(-1)
        total = magnitude.sum()
        probability = magnitude.flatten() / total.clamp_min(1e-12)
        return total - entropy_weight * (probability * probability.clamp_min(1e-12).log()).sum()


class MolecularRegressor(nn.Module):
    def __init__(self, dimension, config, vocab_size=0):
        super().__init__()
        self.kind = config["kind"]
        if self.kind == "kan":
            widths = [dimension] + config["hidden_widths"] + [1]
            self.layers = nn.ModuleList([SplineLayer(i, o, config["grid"], config["degree"],
                0. if n == 0 else -1., 1.) for n, (i, o) in enumerate(zip(widths[:-1], widths[1:]))])
        else:
            self.sequence = MambaEncoder(vocab_size, config["mamba"])
            width = config["mamba"]["width"]
            if self.kind == "mamba":
                self.regressor = nn.Linear(width, 1)
            else:
                self.geometry = GeometryEncoder(config["geometry_encoder"])
                self.fusion_projection = nn.Linear(2 * width, width)
                self.fusion_gate = nn.Linear(2 * width, width)
                self.fusion_norm = nn.LayerNorm(width)
                self.regressor = nn.Sequential(nn.Linear(width, width // 2), nn.GELU(), nn.Dropout(.2), nn.Linear(width // 2, 1))

    def forward(self, x, batch=None, auxiliary=False):
        if self.kind == "kan":
            for layer in self.layers:
                x = layer(x)
            return x[:, 0]
        sequence = self.sequence(batch["tokens"])
        if self.kind == "mamba":
            return self.regressor(masked_mean(sequence, batch["token_mask"]))[:, 0]
        mask = batch["atom_mask"]
        aligned = sequence.gather(1, batch["atom_tokens"][..., None].expand(-1, -1, sequence.shape[-1]))
        spatial = self.geometry(batch)
        pair = torch.cat((aligned, spatial), -1)
        gate = torch.sigmoid(self.fusion_gate(pair))
        fused = self.fusion_norm(self.fusion_projection(pair) + gate * aligned + (1 - gate) * spatial)
        output = self.regressor(masked_mean(fused, mask))[:, 0]
        if auxiliary:
            return output, masked_mean(aligned, mask), masked_mean(spatial, mask)
        return output

    def regularization(self, entropy_weight):
        return sum(layer.regularization(entropy_weight) for layer in self.layers)


def alignment_loss(sequence, geometry, identity, margin):
    first, second = F.normalize(sequence, dim=-1), F.normalize(geometry, dim=-1)
    distances = (first[:, None] - second[None]).square().sum(-1)
    positive = distances.diagonal()
    valid = identity[:, None] != identity[None, :]
    loss = F.relu(positive[:, None] - distances + margin) + F.relu(positive[None, :] - distances + margin)
    return (loss * valid).sum() / (2 * valid.sum().clamp_min(1))


def make_store(smiles, vocabulary, geometries, device):
    vocab = {v: i for i, v in enumerate(vocabulary)}
    parsed = [features.tokenize(s) for s in smiles]
    lengths = np.array([len(t) + 2 for t, _ in parsed])
    atoms = np.array([len(a) for _, a in parsed])
    token_array = np.zeros((len(smiles), int(lengths.max())), dtype=np.int64)
    atom_tokens = np.zeros((len(smiles), int(atoms.max())), dtype=np.int64)
    identities = {s: i for i, s in enumerate(dict.fromkeys(smiles))}
    for i, (tokens, alignment) in enumerate(parsed):
        token_array[i, :lengths[i]] = [2] + [vocab.get(t, 1) for t in tokens] + [3]
        atom_tokens[i, :atoms[i]] = alignment
    arrays = {"tokens": token_array, "atom_tokens": atom_tokens,
              "identity": np.array([identities[s] for s in smiles]), "lengths": lengths, "atoms": atoms}
    if geometries is not None:
        for name in ["coordinates", "atomic_number", "charge", "aromatic", "component"]:
            shape = (len(smiles), int(atoms.max()), 3) if name == "coordinates" else (len(smiles), int(atoms.max()))
            array = np.zeros(shape, dtype=np.float32 if name == "coordinates" else np.int64)
            for i, g in enumerate(geometries):
                if len(g[name]) != atoms[i]:
                    raise ValueError("geometry atom count differs from tokenizer")
                array[i, :atoms[i]] = g[name]
            arrays[name] = array
    return {"lengths_cpu": lengths, "atoms_cpu": atoms,
            **{k: torch.as_tensor(v, device=device) for k, v in arrays.items()}}


def make_batch(store, indices):
    if store is None:
        return None
    ids = torch.as_tensor(indices, dtype=torch.long, device=store["tokens"].device)
    length = int(store["lengths_cpu"][indices].max())
    atoms = int(store["atoms_cpu"][indices].max())
    batch = {"tokens": store["tokens"][ids, :length], "atom_tokens": store["atom_tokens"][ids, :atoms],
             "identity": store["identity"][ids]}
    batch["token_mask"] = torch.arange(length, device=ids.device)[None] < store["lengths"][ids, None]
    batch["atom_mask"] = torch.arange(atoms, device=ids.device)[None] < store["atoms"][ids, None]
    for name in ["coordinates", "atomic_number", "charge", "aromatic", "component"]:
        if name in store:
            batch[name] = store[name][ids, :atoms]
    return batch
