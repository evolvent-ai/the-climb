from __future__ import annotations

import functools
import itertools

import torch


@functools.lru_cache(maxsize=4)
def path_tables(device):
    outgoing_pairs = list(itertools.combinations(range(6), 2))
    gluon_order = [None, None, 0, 1, 2, 3]
    edge_features = torch.zeros((6, 6), dtype=torch.long)
    for first, second in itertools.combinations(range(6), 2):
        if first == 0 and second == 1:
            index = 55
        elif first < 2:
            index = 39 + first * 6 + gluon_order[second]
        else:
            index = 24 + outgoing_pairs.index((gluon_order[first], gluon_order[second]))
        edge_features[first, second] = index
        edge_features[second, first] = index
    source = [44, 50] + [24 + outgoing_pairs.index((particle, 5)) for particle in range(4)]
    target = [43, 49] + [24 + outgoing_pairs.index((particle, 4)) for particle in range(4)]
    previous = {(1 << particle, particle): particle for particle in range(6)}
    layers = []
    for size in range(2, 7):
        parents, edges, current = [], [], {}
        for subset in itertools.combinations(range(6), size):
            mask = sum(1 << particle for particle in subset)
            for last in subset:
                others = [particle for particle in subset if particle != last]
                parents.append([previous[(mask ^ (1 << last), particle)] for particle in others])
                edges.append([particle * 6 + last for particle in others])
                current[(mask, last)] = len(current)
        layers.append((torch.tensor(parents, device=device), torch.tensor(edges, device=device)))
        previous = current
    return edge_features.to(device), torch.tensor(source, device=device), torch.tensor(target, device=device), layers


def colour_path_feature(features, invariant_scale=4., beam_scale=4., edge_clip=40.):
    edge_indices, source_indices, target_indices, layers = path_tables(str(features.device))
    scales = torch.full((57,), invariant_scale, dtype=features.dtype, device=features.device)
    scales[39:51] = beam_scale
    logs = features[:, :57] * scales
    log_shat = logs[:, 55:56]
    edges = torch.exp((log_shat[:, :, None] - logs[:, edge_indices]).clamp(min=-edge_clip, max=edge_clip)).reshape(-1, 36)
    values = torch.exp((log_shat - logs[:, source_indices]).clamp(min=-edge_clip, max=edge_clip))
    target = torch.exp((log_shat - logs[:, target_indices]).clamp(min=-edge_clip, max=edge_clip))
    for parent_indices, connection_indices in layers:
        values = (values[:, parent_indices] * edges[:, connection_indices]).sum(dim=2)
    return (values * target).sum(dim=1).log()
