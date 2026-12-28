from __future__ import annotations

import itertools

import torch
from torch import nn
from torch.nn import functional as functional


class ResidualLayer(nn.Module):
    def __init__(self, width, residual_scale=.3):
        super().__init__()
        self.residual_scale = residual_scale
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width)

    def forward(self, inputs):
        return inputs + self.second(functional.silu(self.first(functional.silu(inputs)))) * self.residual_scale


class PhysicalSurrogate(nn.Module):
    def __init__(self, width=512, depth=5, hel_features=32, canonicalize=False, interactions=False, residual_scale=.3,
                 input_features=57, output_clip=None, output_min=None):
        super().__init__()
        self.canonicalize = canonicalize
        self.interactions = interactions
        self.output_clip = output_clip
        self.output_min = output_min
        self.embedding = nn.Embedding(128, hel_features)
        self.register_buffer('bits', 2 ** torch.arange(8))
        self.register_buffer('pairs', torch.triu_indices(8, 8, offset=1))
        self.initial = nn.Linear(input_features + 8 + 28 + hel_features + (28 if interactions else 0), width)
        self.layers = nn.Sequential(*[ResidualLayer(width, residual_scale) for _ in range(depth)])
        self.output = nn.Linear(width, 1)
        final_pairs = list(itertools.combinations(range(6), 2))
        feature_maps = torch.arange(input_features).repeat(256, 1)
        helicity_maps = torch.arange(256).repeat(256, 1)
        for permutation in itertools.permutations(range(4)):
            code = sum(particle * 4 ** index for index, particle in enumerate(permutation))
            order = list(permutation) + [4, 5]
            for start in [0, 6, 12, 18, 39, 45]:
                feature_maps[code, start:start + 6] = torch.tensor([start + particle for particle in order])
            for index, (first, second) in enumerate(final_pairs):
                pair = tuple(sorted((order[first], order[second])))
                feature_maps[code, 24 + index] = 24 + final_pairs.index(pair)
            helicities = torch.arange(256)
            mapped = helicities & 15
            for new_index, old_index in enumerate(permutation):
                mapped = mapped | (((helicities >> (4 + old_index)) & 1) << (4 + new_index))
            helicity_maps[code] = mapped
        self.register_buffer('feature_maps', feature_maps, persistent=False)
        self.register_buffer('helicity_maps', helicity_maps, persistent=False)
        self.register_buffer('permutation_codes', torch.tensor([1, 4, 16, 64]), persistent=False)
        external_order = [5, 4, 0, 1, 2, 3]
        invariant_features = []
        for first, second in itertools.combinations(range(8), 2):
            if first == 0 and second == 1:
                invariant_features.append(55)
            elif first < 2:
                invariant_features.append(39 + first * 6 + external_order[second - 2])
            else:
                pair = tuple(sorted((external_order[first - 2], external_order[second - 2])))
                invariant_features.append(24 + final_pairs.index(pair))
        self.register_buffer('invariant_features', torch.tensor(invariant_features), persistent=False)

    def canonical(self, features, helicity):
        order = torch.argsort(features[:, :4], dim=1, descending=True)
        codes = (order * self.permutation_codes).sum(dim=1)
        features = features.gather(1, self.feature_maps[codes])
        helicity = self.helicity_maps[codes, helicity]
        cosines = features[:, 12:18]
        sines = features[:, 18:24]
        cosine_ref = cosines[:, :1]
        sine_ref = sines[:, :1]
        rotated_cosines = cosines * cosine_ref + sines * sine_ref
        rotated_sines = sines * cosine_ref - cosines * sine_ref
        features = torch.cat([features[:, :12], rotated_cosines, rotated_sines, features[:, 24:]], dim=1)
        return features, helicity

    def forward(self, features, helicity):
        if self.canonicalize:
            features, helicity = self.canonical(features, helicity)
        helicity = torch.minimum(helicity, 255 - helicity)
        bits = ((helicity[:, None] & self.bits) != 0).to(features.dtype) * 2 - 1
        products = bits[:, self.pairs[0]] * bits[:, self.pairs[1]]
        parts = [features, bits, products, self.embedding(helicity)]
        if self.interactions:
            parts.append(features[:, self.invariant_features] * products)
        inputs = torch.cat(parts, dim=1)
        hidden = functional.silu(self.layers(self.initial(inputs.to(self.initial.weight.dtype))))
        result = self.output(hidden.to(self.output.weight.dtype)).squeeze(1)
        if self.output_clip is not None:
            minimum = -self.output_clip if self.output_min is None else self.output_min
            result = torch.where(torch.isfinite(result), result.clamp(min=minimum, max=self.output_clip), result)
        return result
