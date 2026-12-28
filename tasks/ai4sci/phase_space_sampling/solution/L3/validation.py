from __future__ import annotations

import itertools
import copy
import math
import time

import numpy as np
import torch


def importance_diagnostic(true_weights, proposed_weights, residual=None):
    true_weights = np.asarray(true_weights, dtype=np.float64)
    proposed_weights = np.asarray(proposed_weights, dtype=np.float64)
    if not np.isfinite(proposed_weights).all() or proposed_weights.sum() <= 0 or true_weights.sum() <= 0:
        return {'efficiency': 0., 'log_mse': float('inf')}
    upper = 1.
    budget = true_weights.sum() * .001
    while np.maximum(true_weights - upper * proposed_weights, 0).sum() > budget:
        upper *= 2
        if upper > 1e50:
            return {'efficiency': 0., 'log_mse': float('inf')}
    lower = 0.
    for iteration in range(40):
        middle = (lower + upper) / 2
        if np.maximum(true_weights - middle * proposed_weights, 0).sum() > budget:
            lower = middle
        else:
            upper = middle
    result = {'efficiency': float(true_weights.sum() / (proposed_weights.sum() * upper))}
    result['log_mse'] = float(np.sum(true_weights * residual ** 2) / true_weights.sum()) if residual is not None else 0.
    return result


def oracle_diagnostic(predictions, labels, weights):
    residual = predictions.astype(np.float64) - labels
    true_weights = weights.astype(np.float64)
    proposed_weights = true_weights * np.exp(residual.clip(-100, 100))
    return importance_diagnostic(true_weights, proposed_weights, residual)


class ProposalMetric:
    def __init__(self, data, indices, hel_prob, config):
        features, offset, labels, helicity, weights, validation, log_base, log_density, support = data.concatenate()
        self.config = config
        self.helicity = helicity[indices].cpu().numpy()
        self.labels = labels[indices].double().cpu().numpy()
        self.weights = weights[indices].double().cpu().numpy()
        self.offset = offset[indices].double().cpu().numpy()
        self.log_density = log_density[indices].double().cpu().numpy()
        self.support = support[indices].cpu().numpy()
        if isinstance(hel_prob, torch.Tensor):
            hel_prob = hel_prob.cpu().numpy()
        self.baseline = (log_base[indices].double().cpu().numpy() + np.log(hel_prob[self.helicity]) +
                         math.log(256 * float(config['sample']['density_scale'])))

    def __call__(self, predictions):
        if not self.config['train']['proposal_validation']:
            return oracle_diagnostic(predictions, self.labels, self.weights)
        options = self.config['sample']
        value = predictions.astype(np.float64)
        ceiling = options.get('residual_ceiling')
        if ceiling is not None:
            value = np.minimum(value, self.offset + float(ceiling))
        minimum, maximum = float(options['log_value_min']), float(options['log_value_max'])
        value = np.nan_to_num(value, nan=minimum, posinf=maximum, neginf=minimum)
        value = np.where(self.support, np.clip(value, minimum, maximum), minimum)
        ratio = np.logaddexp(value - self.baseline, math.log(float(options['density_floor'])))
        bounded = np.minimum(ratio, math.log(float(options['score_cap']))) + self.baseline
        proposed_weights = np.exp(bounded - self.log_density - math.log(256))
        residual = bounded - self.labels
        if self.config['train']['validation_normalize_helicity']:
            true_integrals = np.bincount(self.helicity, weights=self.weights, minlength=256)
            model_integrals = np.bincount(self.helicity, weights=proposed_weights, minlength=256)
            ratios = np.divide(model_integrals, true_integrals, out=np.ones(256), where=true_integrals > 0)
            proposed_weights = proposed_weights / ratios[self.helicity]
            residual = residual - np.log(ratios[self.helicity])
        return importance_diagnostic(self.weights, proposed_weights, residual)


@torch.no_grad()
def calibrate_proposal(models, data, edges, hel_prob, config, generator, deadline):
    features, offset, labels, helicity, weights, validation, log_base, log_density, support = data.concatenate()
    indices = torch.where(validation)[0]
    options = config['train']
    maximum = int(options['calibration_events'])
    if len(indices) > maximum:
        indices = indices[torch.randperm(len(indices), device=data.device, generator=generator)[:maximum]]
    dtype = {'float32': torch.float32, 'float16': torch.float16,
             'bfloat16': torch.bfloat16}[config['sample'].get('model_dtype', 'float32')]
    calibration_models = [copy.deepcopy(model).to(device=data.device, dtype=dtype).eval() for model in models]
    for model in calibration_models:
        model.output.float()
    predictions = []
    for chunk in indices.split(int(options['validation_batch'])):
        predictions.append(torch.stack([model(features[chunk], helicity[chunk]) for model in calibration_models], dim=1))
    predictions = torch.cat(predictions).double().cpu().numpy()
    del calibration_models
    common = offset[indices].double().cpu().numpy()
    metric = ProposalMetric(data, indices, hel_prob, config)
    resolution = int(options['calibration_weight_steps'])
    candidates = [tuple([1.] * len(models))]
    candidates.extend(partition for partition in itertools.product(range(resolution + 1), repeat=len(models))
                      if sum(partition) == resolution)
    best = None
    for candidate in candidates:
        model_weights = np.asarray(candidate, dtype=np.float64)
        model_weights = model_weights / model_weights.sum()
        active = model_weights > 0
        selected = predictions[:, active]
        proportions = model_weights[active]
        maximum = selected.max(axis=1)
        average = maximum + np.log((np.exp(selected - maximum[:, None]) * proportions).sum(axis=1))
        center = (selected * proportions).sum(axis=1)
        deviation = np.sqrt(((selected - center[:, None]) ** 2 * proportions).sum(axis=1))
        spreads = options['calibration_spreads'] if active.sum() > 1 else [0.]
        for spread in spreads:
            prediction = average + common + float(spread) * deviation
            diagnostic = metric(prediction)
            record = {'weights': model_weights.tolist(), 'spread': float(spread), **diagnostic}
            if best is None or record['efficiency'] > best['efficiency']:
                best = record
            if time.perf_counter() >= deadline:
                break
        if time.perf_counter() >= deadline:
            break
    active_indices = [index for index, weight in enumerate(best['weights']) if weight > 0]
    selected_models = [models[index] for index in active_indices]
    sampling = {'model_weights': [best['weights'][index] for index in active_indices],
                'ensemble_spread': best['spread'], 'residual_ceiling': config['sample'].get('residual_ceiling')}
    return selected_models, sampling, best
