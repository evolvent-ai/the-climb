"""Rotation-invariant features of one batch of backbones."""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-6)


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def angle(a, b):
    return (unit(a) * unit(b)).sum(-1).clamp(-1., 1.).acos()


def torsion(a, b, c, d):
    axis = unit(c - b)
    v = a - b
    w = d - c
    v = unit(v - (v * axis).sum(-1, keepdim=True) * axis)
    w = unit(w - (w * axis).sum(-1, keepdim=True) * axis)
    return torch.atan2((torch.cross(axis, v, dim=-1) * w).sum(-1), (v * w).sum(-1))


def neighbors(values, idx):
    b = torch.arange(values.shape[0], device=values.device)
    return values[b[:, None, None], idx]


def shift(x, step):
    return x.roll(-step, dims=1)


# Dimensions of the invariant node and pair representations.
NODE_DIM = 384
PAIR_DIM = 64
DISTANCES = 25


@lru_cache(maxsize=1)
def geometry_defaults():
    import yaml

    with Path(__file__).with_name('config.yaml').open() as stream:
        return yaml.safe_load(stream)['geometry']


def sidechain_directions(n, ca, cb):
    axis = unit(cb - ca)
    base = n - ca
    base = unit(base - (base * axis).sum(-1, keepdim=True) * axis)
    tangent = torch.cross(axis, base, dim=-1)
    chi = ca.new_tensor((-math.pi, -math.pi / 3, math.pi / 3))[:, None]
    return (0.375 * axis[..., None, :] + 0.927 *
            (base[..., None, :] * chi.cos() + tangent[..., None, :] * chi.sin()))


def packing_features(n, ca, cb, coords, nb_atoms, idx, valid, settings):
    """Backbone clearance along the three typical first side-chain torsions."""
    directions = sidechain_directions(n, ca, cb)
    gamma_length, distal_length = settings['packing_probe_lengths']
    gamma = cb[..., None, :] + gamma_length * directions
    distal = cb[..., None, :] + distal_length * directions
    distance_unit = settings['packing_distance_unit']
    limit = settings['packing_distance_limit']

    def clearance(probes, atoms):
        delta = probes[..., :, None, :] - atoms[..., None, :, :]
        return norm(delta).amin(-1)

    near = clearance(gamma[:, :, None], nb_atoms[..., :4, :])
    far = clearance(distal[:, :, None], nb_atoms[..., :4, :])
    reverse_near = clearance(neighbors(gamma, idx), coords[:, :, None])
    reverse_far = clearance(neighbors(distal, idx), coords[:, :, None])
    cb_near = norm(gamma[:, :, None] - nb_atoms[..., 4:5, :])
    reverse_cb = norm(neighbors(gamma, idx) - cb[:, :, None, None, :])
    probe_distances = (near, far, reverse_near, reverse_far, cb_near, reverse_cb)
    pair = torch.cat(tuple((d - distance_unit).clamp(-distance_unit, limit) / distance_unit for d in probe_distances), dim=-1)

    positions = torch.arange(ca.shape[1], device=ca.device)
    other = valid & (idx != positions[None, :, None])
    tertiary = valid & ((idx - positions[None, :, None]).abs() >= settings['min_tertiary_separation'])
    node = []
    for d in (near, far, cb_near):
        for include in (other, tertiary):
            selected = include[..., None]
            nearest = d.masked_fill(~selected, limit).amin(2).clamp_max(limit)
            node.append((nearest - distance_unit) / distance_unit)
            for radius in settings['packing_radii']:
                density = ((-0.5 * (d / radius).square()).exp() * selected).sum(2)
                node.append(density.log1p())
    return torch.cat(node, dim=-1), pair


@torch.no_grad()
def features(coords, mask, k, packing=False, settings=None):
    """Return node features, pair features, and chain-local graph indices.

    Atom distances and the components of displacement in an oriented peptide
    frame distinguish a backbone from its mirror image. Padded pairs are marked
    in the last feature channel.
    """
    if settings is None:
        settings = geometry_defaults()
    coords = coords.float()
    length = mask.shape[1]
    n, ca, c, o = coords.unbind(2)
    nca, cac = ca - n, c - ca
    cb = ca - 0.58273431 * torch.cross(nca, cac, dim=-1) + 0.56802827 * nca - 0.54067466 * cac
    atoms = torch.cat((coords, cb.unsqueeze(2)), dim=2)

    x = unit(cac)
    z = unit(torch.cross(x, n - ca, dim=-1))
    frame = torch.stack((x, torch.cross(z, x, dim=-1), z), dim=-1)
    positions = torch.arange(length, device=ca.device)
    nn = shift(n, 1)
    can = shift(ca, 1)
    cp = shift(c, -1)

    next_mask = mask & shift(mask, 1) & (positions + 1 < length) & (norm(nn - c) < settings['peptide_link_max'])
    prev_mask = shift(next_mask, -1)
    phi = torsion(cp, n, ca, c)
    psi = torsion(n, ca, c, nn)
    omega = torsion(ca, c, nn, can)
    tor = torch.stack((phi, psi, omega), -1)
    tmask = torch.stack((prev_mask, next_mask, next_mask), -1)
    parts = []
    for harmonic in settings['torsion_harmonics']:
        parts.extend(((tor * harmonic).cos() * tmask, (tor * harmonic).sin() * tmask))
    parts.append(tmask)

    # Bond lengths are centred in Angstroms, bond angles in radians. The
    # scale factors put natural variation roughly on a unit scale.
    lengths = settings['bond_length_centers']
    scales = settings['bond_length_scales']
    clip = settings['bond_feature_limit']
    lens = torch.stack((
        (norm(nca) - lengths[0]) * scales[0],
        (norm(cac) - lengths[1]) * scales[1],
        (norm(o - c) - lengths[2]) * scales[2],
        (norm(nn - c) - lengths[3]) * scales[3] * next_mask,
        (norm(cp - n) - lengths[3]) * scales[3] * prev_mask,
    ), -1).clamp(-clip, clip)
    angle_centers = settings['bond_angle_centers_deg']
    scales = settings['bond_angle_scales']
    ang = torch.stack((
        (angle(n - ca, c - ca) - math.radians(angle_centers[0])) * scales[0],
        (angle(ca - c, o - c) - math.radians(angle_centers[1])) * scales[1],
        (angle(ca - c, nn - c) - math.radians(angle_centers[2])) * scales[2] * next_mask,
        (angle(o - c, nn - c) - math.radians(angle_centers[3])) * scales[3] * next_mask,
        (angle(cp - n, ca - n) - math.radians(angle_centers[4])) * scales[4] * prev_mask,
        torch.sin(torsion(n, ca, c, o) - psi) * next_mask * settings['carbonyl_torsion_scale'],
    ), -1).clamp(-clip, clip)
    intrinsic = torch.cat((lens, ang), -1)
    parts.extend((intrinsic, shift(intrinsic, -1) * prev_mask[..., None],
                  shift(intrinsic, 1) * next_mask[..., None]))
    for step in settings['atom_offsets']:
        take = positions + step
        valid = mask & shift(mask, step) & (take >= 0) & (take < length)
        delta = shift(atoms, step) - ca.unsqueeze(-2)
        # Explicit products retain float32 accuracy even when TF32 is enabled.
        local = (delta.unsqueeze(-1) * frame.unsqueeze(2)).sum(-2)
        parts.append((local / settings['atom_position_unit']).clamp(-4, 4).flatten(2) * valid[..., None])
        parts.append(valid[..., None])

    # Use one common origin for density and distance calculations.
    centered = cb - cb[:, :1]
    dist = torch.cdist(centered, centered, compute_mode="donot_use_mm_for_euclid_dist")
    dist = dist.masked_fill(~mask[:, None, :], 1e5)
    for cutoff in settings['density_radii']:
        contacts = (dist < cutoff).float()
        count = contacts.sum(-1)
        parts.append(torch.log1p(count)[..., None] - settings['density_log_center'])
        mean_pos = contacts @ (ca - ca[:, :1])
        delta = mean_pos / count[..., None].clamp_min(1) - (ca - ca[:, :1])
        parts.append(((delta.unsqueeze(-1) * frame).sum(-2) / cutoff).clamp(-1, 1))
    node = torch.cat(parts, dim=-1)
    node = F.pad(node, (0, 192 - node.shape[-1]))
    # Side-chain types can favour distinct bond-angle distributions at the
    # same torsions. Supply the local shape and the centre of each chain's
    # distribution as separate inputs.
    internal = torch.cat((intrinsic, parts[0], parts[1]), dim=-1)
    count = mask.sum(1, keepdim=True).clamp_min(1)[..., None]
    mean = (internal * mask[..., None]).sum(1, keepdim=True) / count
    sd = (((internal - mean).square() * mask[..., None]).sum(1, keepdim=True) / count + settings['variance_floor']).sqrt()
    extra = [mean.expand_as(internal), sd.expand_as(internal), (internal - mean) / sd]
    for step in settings['torsion_offsets']:
        take = positions + step
        valid = mask & shift(mask, step) & (take >= 0) & (take < length)
        extra.append(shift(torch.cat(parts[:2], dim=-1), step) * valid[..., None])
    for step in settings['ca_offsets']:
        take = positions + step
        valid = mask & shift(mask, step) & (take >= 0) & (take < length)
        delta = shift(ca, step) - ca
        local = (delta[..., None] * frame).sum(-2) / settings['ca_position_unit']
        extra.append(local.clamp(-3, 3) * valid[..., None])
    # Smooth directional density in the local backbone frame. Combining rays
    # along CA->CB, CA->N and CA->C distinguishes occluded and exposed faces.
    directions = unit(torch.stack((cb-ca, n-ca, c-ca), dim=-2))
    ca_delta = ca[:, None] - ca[:, :, None]
    cos_a = (directions @ unit(ca_delta).transpose(-1, -2))
    near_seq = (positions[:, None] - positions[None]).abs() >= settings['min_tertiary_separation']
    for radius in settings['directional_radii']:
        weights = torch.exp(-0.5 * (dist / radius).square()) * near_seq
        for rays in (cos_a.clamp_min(0), (-cos_a).clamp_min(0)):
            extra.append(torch.log1p((rays.square() * weights[:, :, None]).sum(-1)))
    to_end = torch.stack((positions.expand_as(mask), mask.sum(-1, keepdim=True)-positions-1), -1)
    extra.append((to_end.clamp(0, settings['terminus_span']).float() + 1).log() / settings['terminus_log_scale'])
    node = torch.cat((node, *extra), dim=-1)

    _, idx = dist.topk(min(k, length), dim=-1, largest=False, sorted=True)
    valid_nb = neighbors(mask, idx) & mask[:, :, None]
    if idx.shape[-1] < k:
        idx = F.pad(idx, (0, k - idx.shape[-1]))
        valid_nb = F.pad(valid_nb, (0, k - valid_nb.shape[-1]))
    nb_atoms = neighbors(atoms, idx)
    pair_d = norm(atoms[:, :, None, :, None] - nb_atoms[:, :, :, None]).flatten(-2)
    delta = nb_atoms[..., 1, :] - ca[:, :, None]
    direction = unit(delta)
    nf = neighbors(frame, idx)
    orient = (frame[:, :, None, :, :, None] * nf[..., :, None, :]).sum(-3).flatten(-2)
    local_i = (direction[..., None] * frame[:, :, None]).sum(-2)
    local_j = (-direction[..., None] * nf).sum(-2)
    offset = idx - positions[None, :, None]
    # Logarithmic sequence separation for distant contacts, exact separation
    # retained separately for a learned embedding.
    seq_dist = offset.sign() * torch.log1p(offset.abs().float()) / settings['separation_log_scale']
    near = offset.clamp(-32, 32)
    pair = torch.cat((pair_d.clamp_max(settings['pair_distance_limit']), orient, local_i, local_j,
                      seq_dist[..., None], near[..., None]), dim=-1)
    # Backbone hydrogen bond geometry in both directions. H is the virtual
    # amide hydrogen opposite the previous carbonyl oxygen.
    h = n + unit(cp - shift(o, -1))
    nb_h = neighbors(h, idx)
    floor = settings['hbond_distance_floor']
    energy_limit = settings['hbond_energy_limit']

    def hbond(oxygen, carbon, donor, hydrogen):
        on = norm(oxygen - donor).clamp_min(floor)
        ch = norm(carbon - hydrogen).clamp_min(floor)
        oh = norm(oxygen - hydrogen).clamp_min(floor)
        cn = norm(carbon - donor).clamp_min(floor)
        return (27.888 * (1/on + 1/ch - 1/oh - 1/cn)).clamp(-energy_limit, energy_limit)
    donor = hbond(nb_atoms[..., 3, :], nb_atoms[..., 2, :], n[:, :, None], h[:, :, None])
    acceptor = hbond(o[:, :, None], c[:, :, None], nb_atoms[..., 0, :], nb_h)
    donor = donor * prev_mask[:, :, None]
    acceptor = acceptor * neighbors(prev_mask, idx)
    # Keep indices 0:42 identical across model sizes.
    pair = torch.cat((pair, donor[..., None], acceptor[..., None]), dim=-1)
    if packing:
        packing_node, packing_pair = packing_features(n, ca, cb, coords, nb_atoms, idx, valid_nb, settings)
        node = torch.cat((node, packing_node), dim=-1)
        pair = torch.cat((pair, packing_pair), dim=-1)
    node = F.pad(node, (0, NODE_DIM - node.shape[-1]))
    pair = F.pad(pair, (0, PAIR_DIM - 1 - pair.shape[-1]))
    pair = torch.cat((pair, valid_nb[..., None]), dim=-1)
    return node, pair, idx


@torch.no_grad()
def sidechain_targets(coords, extra, idx, packing=False, settings=None):
    """Rotamer and contact labels from sidechains on the training structures."""
    if settings is None:
        settings = geometry_defaults()
    n, ca, _, _ = coords.unbind(2)
    cb, cg, center = extra.unbind(2)
    chi = torsion(n, ca, cb, cg)
    phase = 4 * math.pi / 3 if packing else math.pi
    chi_bin = ((chi + phase).remainder(2 * math.pi) * (3 / (2 * math.pi))).long().clamp(0, 2)
    chi_bin = torch.where(torch.isfinite(chi), chi_bin, -100)
    nb_center = neighbors(center, idx)
    d = norm(center[:, :, None] - nb_center)
    dist_bin = ((d - settings['sidechain_contact_start']) / settings['sidechain_contact_bin_width']).long().clamp(0, 11)
    dist_bin = torch.where(torch.isfinite(d), dist_bin, -100)
    return chi_bin, dist_bin
