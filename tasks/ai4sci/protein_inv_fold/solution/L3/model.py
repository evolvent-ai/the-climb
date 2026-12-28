"""Spatial graph encoder and conditional masked sequence decoder."""
from __future__ import annotations


import torch
from torch import nn
import torch.nn.functional as F

from geometry import DISTANCES, NODE_DIM, PAIR_DIM, neighbors, unit

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
NUM_AA = len(ALPHABET)
MASK_ID = NUM_AA


def backbone_frames(xyz):
    n, ca, c, _ = xyz.float().unbind(2)
    x = unit(c - ca)
    z = unit(torch.cross(x, n - ca, dim=-1))
    return ca - ca[:, :1], torch.stack((x, torch.cross(z, x, dim=-1), z), dim=-1)


class PointAttention(nn.Module):
    """Measure distances between learned points in the two peptide frames."""

    def __init__(self, width, heads, points, radius):
        super().__init__()
        self.heads = heads
        self.points = points
        self.radius = radius
        self.project = nn.Linear(width, 9 * heads * points)
        self.precision = nn.Parameter(torch.zeros(heads))
        self.readout = nn.Linear(4 * points * heads, width, bias=False)

    def distances(self, h, idx, frames):
        ca, frame = frames
        local = self.project(h).view(*h.shape[:2], 3, self.heads, self.points, 3)
        with torch.autocast(h.device.type, enabled=False):
            # Subtract the same origin from all CA coordinates before rotation
            # and accumulation. These small 3D operations need float precision.
            world = (frame[:, :, None, None, None] * local.float()[..., None, :]).sum(-1)
            world = world + ca[:, :, None, None, None]
            q, k, value = world.unbind(2)
            diff = q[:, :, None] - neighbors(k, idx)
            d2 = diff.square().sum(-1).mean(-1)
            score = -d2 * F.softplus(self.precision) / (2 * self.radius ** 2)
        return score.to(h.dtype), value

    def aggregate(self, value, idx, weight, frames):
        ca, frame = frames
        delta = neighbors(value, idx) - ca[:, :, None, None, None]
        v = (weight.float()[..., None] * delta).sum(2)
        local = (frame[:, :, None, None] * v[..., None]).sum(-2) / self.radius
        length = (local.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        return self.readout(torch.cat((local, length), dim=-1).flatten(2))


class SpatialBlock(nn.Module):
    """Pass messages between oriented residue pairs and update their states."""

    def __init__(self, width, edge, heads, dropout, cfg):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.ends = nn.Linear(width, 2 * edge)
        edge_hidden = cfg.get('edge_expansion', 2) * edge
        node_hidden = cfg.get('spatial_expansion', 3) * width
        self.msg = nn.Sequential(nn.Linear(edge, edge_hidden), nn.GELU(approximate="tanh"),
                                 nn.Linear(edge_hidden, edge))
        self.edge_norm = nn.LayerNorm(edge)
        self.score = nn.Linear(edge, heads)
        self.value = nn.Linear(edge, width)
        self.node_qkv = nn.Linear(width, 3 * width, bias=False) if cfg.get('pair_attention') else None
        points = cfg.get('point_channels', 0)
        self.points = PointAttention(width, heads, points, cfg['point_radius']) if points else None
        self.node_out = nn.Linear(width, width)
        self.node_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, node_hidden), nn.GELU(approximate="tanh"),
                                 nn.Dropout(dropout), nn.Linear(node_hidden, width))
        self.final_norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edge, idx, valid, frames):
        source, dest = self.ends(h).chunk(2, dim=-1)
        update = self.msg(source.unsqueeze(2) + neighbors(dest, idx) + edge)
        edge = self.edge_norm(edge + update)
        score = self.score(edge)
        value = self.value(edge).unflatten(-1, (self.heads, -1))
        if self.node_qkv is not None:
            q, k, v = self.node_qkv(h).unflatten(-1, (3, self.heads, self.head_dim)).unbind(2)
            score = score + (q[:, :, None] * neighbors(k, idx)).sum(-1) * self.head_dim ** -0.5
            value = value + neighbors(v, idx)
        if self.points is not None:
            point_scores, point_values = self.points.distances(h, idx, frames)
            score = score + point_scores
        weight = score.masked_fill(~valid[..., None], -1e4).softmax(2).unsqueeze(-1)
        agg = (value * weight).sum(2).flatten(-2)
        if self.points is not None:
            agg = agg + self.points.aggregate(point_values, idx, weight, frames)
        h = self.node_norm(h + self.drop(self.node_out(agg)))
        h = self.final_norm(h + self.drop(self.ffn(h)))
        return h, edge


class SwiGLU(nn.Module):
    def forward(self, x):
        gate, value = x.chunk(2, dim=-1)
        return F.silu(gate) * value


def rotary(x, cos, sin):
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class AttentionBlock(nn.Module):
    def __init__(self, width, heads, dropout, cfg):
        super().__init__()
        self.qkv = nn.Linear(width, width * 3)
        self.heads = heads
        self.proj = nn.Linear(width, width)
        self.ln = nn.LayerNorm(width)
        expansion = cfg['expansion']
        if cfg.get('gated_ffn'):
            hidden = (2 * width * expansion + 47) // 48 * 16
            self.ffn = nn.Sequential(nn.Linear(width, 2 * hidden), SwiGLU(),
                                     nn.Dropout(dropout), nn.Linear(hidden, width))
        else:
            self.ffn = nn.Sequential(nn.Linear(width, width * expansion),
                                     nn.GELU(approximate="tanh"), nn.Dropout(dropout),
                                     nn.Linear(width * expansion, width))
        rotary_base = cfg.get('rotary_base')
        frequencies = None
        if rotary_base:
            dim = width // heads
            frequencies = rotary_base ** (-torch.arange(0, dim, 2).float() / dim)
        self.register_buffer('rotary_frequencies', frequencies, persistent=False)
        self.ln2 = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)
        self.bias_scale = nn.Parameter(torch.ones(heads)) if cfg.get('scale_attention_bias') else None
        self.scale_min = cfg.get('scale_bias_min', 0.05)
        self.scale_max = cfg.get('scale_bias_max', 5.0)

    def forward(self, h, bias):
        batch, length, width = h.shape
        q, k, v = self.qkv(h).view(batch, length, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if self.rotary_frequencies is not None:
            phase = torch.arange(length, device=h.device)[:, None] * self.rotary_frequencies
            cos, sin = phase.cos().to(q.dtype), phase.sin().to(q.dtype)
            q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        if self.bias_scale is not None:
            scales = self.bias_scale.to(bias.dtype).clamp(self.scale_min, self.scale_max)
            bias = bias * scales[None, :, None, None]
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        out = self.proj(ctx.transpose(1, 2).reshape(batch, length, width))
        h = self.ln(h + self.drop(out))
        return self.ln2(h + self.drop(self.ffn(h)))


class TriangleUpdate(nn.Module):
    """Update each directed edge via paths through common neighbours."""

    def __init__(self, edge, hidden):
        super().__init__()
        self.project = nn.Linear(edge, hidden * 4)
        self.norm = nn.LayerNorm(hidden)
        self.output = nn.Linear(hidden, edge)
        self.gate = nn.Linear(edge, edge)
        self.hidden = hidden

    def forward(self, edge, idx, valid):
        batch, length, k = idx.shape
        values, gates = self.project(edge).chunk(2, dim=-1)
        a, b = ((values * gates.sigmoid()) * valid[..., None]).chunk(2, dim=-1)
        shape = (batch, self.hidden, length, length)
        indices = idx[:, None].expand(-1, self.hidden, -1, -1)
        a = a.new_zeros(shape).scatter_add(3, indices, a.permute(0, 3, 1, 2))
        b = b.new_zeros(shape).scatter_add(3, indices, b.permute(0, 3, 1, 2))
        # A triangle with vertices i, j, t contributes a_it * b_jt to edge ij.
        summed = (a @ b.transpose(2, 3)).gather(3, indices).permute(0, 2, 3, 1)
        return edge + self.gate(edge).sigmoid() * self.output(self.norm(summed))


class DensePairBias(nn.Module):
    """Continuous CA distance and signed sequence offset for every attention head."""

    def __init__(self, heads, cfg):
        super().__init__()
        channels = cfg['dense_channels']
        self.bins = cfg['dense_bins']
        self.max_distance = cfg.get('dense_distance_max', 32.)
        self.window = cfg.get('sequence_window', 32) + 1
        self.register_buffer('centers', torch.linspace(0., self.max_distance, self.bins), persistent=False)
        self.seq = nn.Embedding(2 * self.window + 1, channels)
        self.dist = nn.Linear(self.bins + 1, channels)
        self.out = nn.Sequential(nn.LayerNorm(channels), nn.GELU(approximate="tanh"),
                                 nn.Linear(channels, heads * 2))

    def forward(self, ca):
        with torch.autocast(ca.device.type, enabled=False):
            d = torch.cdist(ca.float(), ca.float(), compute_mode="donot_use_mm_for_euclid_dist")
            radial = torch.exp(-((d[..., None] - self.centers) / (self.max_distance / self.bins)).square())
            radial = torch.cat((radial, torch.log1p(d[..., None]) / 3), dim=-1)
        p = torch.arange(ca.shape[1], device=ca.device)
        delta = (p[None, :] - p[:, None]).clamp(-self.window, self.window) + self.window
        h = self.dist(radial)
        return self.out(h + self.seq(delta).to(h.dtype)).permute(0, 3, 1, 2)


class InverseFoldingModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["width"]
        edge = cfg["edge_width"]
        heads = cfg["heads"]
        drop = cfg["dropout"]
        self.k = cfg["neighbors"]
        self.packing = cfg.get("packing", False)
        self.num_rbf = cfg["radial_bins"]
        self.register_buffer("centers", torch.linspace(cfg["radial_min"], cfg["radial_max"],
                                                       self.num_rbf), persistent=False)
        self.radial_width = cfg["radial_width"]
        self.window = cfg.get('sequence_window', 32)
        self.pos = nn.Embedding(2 * self.window + 1, edge)
        self.environment = cfg.get("environment", False)
        node_dim = NODE_DIM if self.environment else 192
        pair_dim = PAIR_DIM if self.environment else 48
        self.node_in = nn.Sequential(nn.Linear(node_dim, width), nn.LayerNorm(width),
                                     nn.GELU(approximate="tanh"), nn.Linear(width, width))
        self.pair_geo = nn.Linear(self.num_rbf * DISTANCES, edge, bias=False)
        self.pair_aux = nn.Linear(pair_dim, edge)
        self.pair_ln = nn.LayerNorm(edge)
        hidden_edge = cfg.get('edge_expansion', 2) * edge
        self.pair_mlp = nn.Sequential(nn.Linear(edge, hidden_edge), nn.GELU(approximate="tanh"),
                                      nn.Linear(hidden_edge, edge), nn.LayerNorm(edge))
        self.has_points = bool(cfg.get('point_channels'))
        self.graph = nn.ModuleList(SpatialBlock(width, edge, heads, drop, cfg)
                                   for _ in range(cfg["spatial_layers"]))
        tri = cfg.get('triangle_channels', 0)
        self.triangle = nn.ModuleList(TriangleUpdate(edge, tri) for _ in self.graph) if tri else None
        self.dense = DensePairBias(heads, cfg) if cfg.get('dense_channels') else None
        self.bias = nn.Linear(edge, heads * 2)
        self.base_bias = nn.Parameter(torch.zeros(2, heads))
        self.encoder = nn.ModuleList(AttentionBlock(width, heads, drop, cfg)
                                     for _ in range(cfg["encoder_layers"]))
        self.decoder = nn.ModuleList(AttentionBlock(width, heads, drop, cfg)
                                     for _ in range(cfg["decoder_layers"]))
        self.token = nn.Embedding(NUM_AA + 1, width)
        self.geom_readout = nn.Linear(width, NUM_AA)
        self.readout = nn.Linear(width, NUM_AA)
        self.rotamer = nn.Linear(width, NUM_AA * 3)
        self.contact = nn.Linear(edge, 12)

    def _bias(self, weights, idx, valid, mask, base):
        b, length, _, heads = weights.shape
        zeros = weights.new_zeros(b, length, heads, length)
        indices = idx[:, :, None, :].expand(-1, -1, heads, -1)
        # Invalid padding entries can share an index with a valid edge.
        weights = (weights + base.to(weights.dtype)) * valid[..., None]
        result = zeros.scatter_add(3, indices, weights.transpose(2, 3)).transpose(1, 2)
        return result.masked_fill(~mask[:, None, None], -1e4).contiguous()

    def encode(self, node, pair, idx, mask, xyz, with_aux=False):
        if not self.environment:
            node = node[..., :192]
            pair = torch.cat((pair[..., :42], pair.new_zeros((*pair.shape[:-1], 5)),
                              pair[..., -1:]), -1)
        valid = pair[..., -1].bool()
        offset = (idx - torch.arange(idx.shape[1], device=idx.device)[None, :, None])
        offset = offset.clamp(-self.window, self.window)
        d = pair[..., :DISTANCES]
        rbf = torch.exp(-((d[..., None] - self.centers.to(d.dtype)) / self.radial_width).square())
        # Difference from CA-CA isolates the effect of atom orientation.
        dist_feat = (d - d[..., 6:7]).clamp(-10, 10)
        other = torch.cat((dist_feat, pair[..., DISTANCES:41],
                           (offset[..., None].to(d.dtype) / self.window), pair[..., 42:]), dim=-1)
        edge = self.pair_ln(self.pair_geo(rbf.flatten(-2)) + self.pair_aux(other) +
                            self.pos(offset + self.window).to(node.dtype))
        edge = self.pair_mlp(edge)
        h = self.node_in(node)
        frames = backbone_frames(xyz) if self.has_points else None
        for i, layer in enumerate(self.graph):
            if self.triangle:
                edge = self.triangle[i](edge, idx, valid)
            h, edge = layer(h, edge, idx, valid, frames)
        enc_w, dec_w = self.bias(edge).chunk(2, dim=-1)
        enc_bias = self._bias(enc_w, idx, valid, mask, self.base_bias[0])
        dec_bias = self._bias(dec_w, idx, valid, mask, self.base_bias[1])
        if self.dense is not None:
            geom_enc, geom_dec = self.dense(xyz[:, :, 1]).chunk(2, dim=1)
            enc_bias = enc_bias + geom_enc
            dec_bias = dec_bias + geom_dec
        for layer in self.encoder:
            h = layer(h, enc_bias)
        contact = self.contact(edge) if with_aux else None
        return h, dec_bias, contact

    def decode(self, enc, bias, tokens):
        h = enc + self.token(tokens).to(enc.dtype)
        for layer in self.decoder:
            h = layer(h, bias)
        return self.readout(h)

    def forward(self, node, pair, idx, mask, tokens, xyz, context_noise=0.0, context_temperature=1.0):
        h, bias, contact = self.encode(node, pair, idx, mask, xyz, with_aux=True)
        geometry = self.geom_readout(h)
        if context_noise:
            # Train this decoder on some plausible, non-native neighbours of
            # the masked sites, as it will see during iterative sampling.
            with torch.no_grad():
                probs = geometry.float().div(context_temperature).softmax(-1)
                alternatives = torch.multinomial(probs.flatten(0, 1), 1).reshape_as(tokens)
                rate = context_noise * torch.rand((tokens.shape[0], 1), device=tokens.device)
                change = torch.rand(tokens.shape, device=tokens.device) < rate
                tokens = torch.where(change & mask & (tokens != MASK_ID), alternatives, tokens)
        return self.decode(h, bias, tokens), geometry, self.rotamer(h), contact


def build_model(config):
    return InverseFoldingModel(config["model"])
