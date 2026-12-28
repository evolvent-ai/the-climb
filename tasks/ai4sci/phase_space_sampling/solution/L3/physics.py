from __future__ import annotations

import math
import functools

import torch


@functools.lru_cache(maxsize=32)
def kinematic_tables(mass, device, dtype):
    masses = torch.tensor([0., 0., 0., 0., mass, mass], device=device, dtype=dtype)
    jet_pairs = torch.triu_indices(4, 4, offset=1, device=device)
    final_pairs = torch.triu_indices(6, 6, offset=1, device=device)
    return masses, jet_pairs, final_pairs


def chili_kinematics(coords, mass=172.5, energy=13000., pt_min=20., jet_delta_r=.4, cut_margin=.00001,
                     inverse_pt2_floor=1e-7):
    count = len(coords)
    maximum_pt = energy / 2
    minimum_pt_squared = pt_min ** 2
    maximum_pt_squared = maximum_pt ** 2
    sum_px = torch.zeros(count, device=coords.device, dtype=coords.dtype)
    sum_py = torch.zeros_like(sum_px)
    sum_plus = torch.zeros_like(sum_px)
    sum_minus = torch.zeros_like(sum_px)
    transverse = []
    rapidities = []
    cosines = []
    sines = []
    log_jacobian = torch.full_like(sum_px, math.log(2 * math.pi / energy ** 2))
    log_angular_factor = math.log(2 * math.pi / (32 * math.pi ** 3))
    for particle in range(4):
        inverse_pt_squared = (1 / minimum_pt_squared + coords[:, particle * 3] *
                              (1 / maximum_pt_squared - 1 / minimum_pt_squared))
        pt_squared = inverse_pt_squared.clamp(min=inverse_pt2_floor).reciprocal()
        pt = pt_squared.sqrt()
        rapidity_bound = torch.acosh((maximum_pt / pt).clamp(min=1))
        rapidity = (2 * coords[:, particle * 3 + 1] - 1) * rapidity_bound
        relative_phi = torch.zeros_like(sum_px) if particle == 0 else coords[:, particle * 3 + 2] * (2 * math.pi)
        phi = torch.atan2(sum_py, sum_px) + relative_phi
        cosine, sine = phi.cos(), phi.sin()
        sum_px = sum_px + pt * cosine
        sum_py = sum_py + pt * sine
        sum_plus = sum_plus + pt * rapidity.exp()
        sum_minus = sum_minus + pt * (-rapidity).exp()
        transverse.append(pt)
        rapidities.append(rapidity)
        cosines.append(cosine)
        sines.append(sine)
        log_jacobian = log_jacobian + 2 * pt_squared.log() + math.log(1 / minimum_pt_squared - 1 / maximum_pt_squared)
        log_jacobian = log_jacobian + (2 * rapidity_bound).clamp(min=1e-20).log() + log_angular_factor
    raw_pt = 2 * mass * maximum_pt * coords[:, 12] / (2 * mass + maximum_pt * (1 - coords[:, 12]))
    raw_pt = raw_pt.clamp(min=1e-8, max=maximum_pt)
    rapidity_bound = torch.acosh((maximum_pt / raw_pt).clamp(min=1))
    rapidity = (2 * coords[:, 13] - 1) * rapidity_bound
    phi = torch.atan2(sum_py, sum_px) + coords[:, 14] * (2 * math.pi)
    px = raw_pt * phi.cos() - sum_px / 2
    py = raw_pt * phi.sin() - sum_py / 2
    pt = (px.square() + py.square()).sqrt().clamp(min=1e-8)
    transverse_mass = (pt.square() + mass ** 2).sqrt()
    transverse.append(pt)
    rapidities.append(rapidity)
    cosines.append(px / pt)
    sines.append(py / pt)
    sum_px = sum_px + px
    sum_py = sum_py + py
    sum_plus = sum_plus + transverse_mass * rapidity.exp()
    sum_minus = sum_minus + transverse_mass * (-rapidity).exp()
    raw_jacobian = raw_pt * maximum_pt / (mass * (2 * mass + maximum_pt)) * (2 * mass + raw_pt).square()
    log_jacobian = log_jacobian + raw_jacobian.clamp(min=1e-20).log() + (2 * rapidity_bound).clamp(min=1e-20).log() + log_angular_factor
    transverse_mass = (mass ** 2 + sum_px.square() + sum_py.square()).sqrt()
    remaining_plus = energy - sum_plus
    remaining_minus = energy - sum_minus
    minimum_rapidity = -(remaining_minus / transverse_mass).clamp(min=1e-20).log()
    maximum_rapidity = (remaining_plus / transverse_mass).clamp(min=1e-20).log()
    rapidity = minimum_rapidity + coords[:, 15] * (maximum_rapidity - minimum_rapidity)
    rapidity = rapidity.clamp(min=-40, max=40)
    pt = (sum_px.square() + sum_py.square()).sqrt().clamp(min=1e-8)
    transverse.append(pt)
    rapidities.append(rapidity)
    cosines.append(-sum_px / pt)
    sines.append(-sum_py / pt)
    log_jacobian = log_jacobian + (maximum_rapidity - minimum_rapidity).clamp(min=1e-20).log()
    parton_plus = sum_plus + transverse_mass * rapidity.exp()
    parton_minus = sum_minus + transverse_mass * (-rapidity).exp()
    fractions = torch.stack([parton_plus, parton_minus], dim=1) / energy
    valid = (remaining_plus > 0) & (remaining_minus > 0) & (maximum_rapidity > minimum_rapidity)
    valid = valid & (fractions.max(dim=1).values <= 1.000001)
    transverse = torch.stack(transverse, dim=1)
    rapidities = torch.stack(rapidities, dim=1)
    cosines = torch.stack(cosines, dim=1)
    sines = torch.stack(sines, dim=1)
    _, jet_pairs, _ = kinematic_tables(mass, str(coords.device), coords.dtype)
    delta_rapidity = rapidities[:, jet_pairs[0]] - rapidities[:, jet_pairs[1]]
    cosine_delta = cosines[:, jet_pairs[0]] * cosines[:, jet_pairs[1]] + sines[:, jet_pairs[0]] * sines[:, jet_pairs[1]]
    angle_delta = torch.acos(cosine_delta.clamp(min=-1, max=1))
    valid = valid & ((delta_rapidity.square() + angle_delta.square()).min(dim=1).values >= (jet_delta_r - cut_margin) ** 2)
    return transverse, rapidities, cosines, sines, fractions, log_jacobian, valid


def physical_features(coords, mass=172.5, energy=13000., pt_min=20., jet_delta_r=.4, cut_margin=.00001,
                      inverse_pt2_floor=1e-7, features=None):
    options = features or {}
    transverse, rapidity, cosine, sine, fractions, log_jacobian, valid = chili_kinematics(coords, mass, energy, pt_min,
                                                                                    jet_delta_r, cut_margin, inverse_pt2_floor)
    count = len(coords)
    masses, _, pairs = kinematic_tables(mass, str(coords.device), coords.dtype)
    transverse_mass = (transverse.square() + masses.square()).sqrt()
    delta_rapidity = rapidity[:, pairs[0]] - rapidity[:, pairs[1]]
    cosine_delta = cosine[:, pairs[0]] * cosine[:, pairs[1]] + sine[:, pairs[0]] * sine[:, pairs[1]]
    invariants = 2 * (transverse_mass[:, pairs[0]] * transverse_mass[:, pairs[1]] *
                      torch.cosh(delta_rapidity.clamp(min=-50, max=50)) -
                      transverse[:, pairs[0]] * transverse[:, pairs[1]] * cosine_delta)
    invariants = (invariants / mass ** 2).clamp(min=1e-8).log() / float(options.get('invariant_scale', 4))
    log_fractions = fractions.clamp(min=1e-12).log()
    log_remainder = (1 - fractions).clamp(min=1e-12).log()
    log_transverse = (transverse / mass).clamp(min=1e-10).log()
    log_mt = (transverse_mass / mass).log()
    beam_plus = math.log(energy / mass) + log_fractions[:, :1] + log_mt - rapidity
    beam_minus = math.log(energy / mass) + log_fractions[:, 1:] + log_mt + rapidity
    shat = fractions.prod(dim=1).clamp(min=1e-20) * (energy / mass) ** 2
    offset = (log_jacobian - float(options.get('pdf_x_power', 2.3)) * log_fractions.sum(dim=1) +
              float(options.get('pdf_endpoint_power', 5)) * log_remainder.sum(dim=1) -
              float(options.get('matrix_scale_power', 4)) * shat.log())
    offset = offset - float(options.get('offset_shift', 20))
    inputs = torch.cat([log_transverse / float(options.get('transverse_scale', 3)),
                        rapidity / float(options.get('rapidity_scale', 4)), cosine, sine, invariants,
                        beam_plus / float(options.get('beam_scale', 4)), beam_minus / float(options.get('beam_scale', 4)),
                        log_fractions / float(options.get('fraction_scale', 4)), log_remainder / float(options.get('fraction_scale', 4)),
                        shat.log()[:, None] / float(options.get('invariant_scale', 4)),
                        (log_jacobian[:, None] - float(options.get('jacobian_center', 30))) /
                        float(options.get('jacobian_scale', 10))], dim=1)
    if options.get('colour_paths', False):
        from colour_features import colour_path_feature
        paths = colour_path_feature(inputs, invariant_scale=float(options.get('invariant_scale', 4)),
                                    beam_scale=float(options.get('beam_scale', 4)),
                                    edge_clip=float(options.get('path_edge_clip', 40)))
        offset = offset + paths * float(options.get('path_offset_weight', 0))
        inputs = torch.cat([inputs, paths[:, None] / float(options.get('path_scale', 10))], dim=1)
    clip = float(options.get('feature_clip', 20))
    offset_clip = float(options.get('offset_clip', 100))
    inputs = torch.nan_to_num(inputs, nan=0., posinf=clip, neginf=-clip).clamp(min=-clip, max=clip)
    return inputs, offset.clamp(min=-offset_clip, max=offset_clip), valid
