"""Frozen spectral_nodewise task adaptation with simultaneous intervals.
Uses observed data only. Published primitives and task adaptations are
identified in the accompanying method metadata; empirical calibration
does not supply a whole-model-class finite-sample coverage theorem."""
from __future__ import annotations
import math
LAST_DIAGNOSTICS = {}
from statistics import NormalDist
import numpy as np
LEVEL = 1
SCIENTIFIC_LEVEL = 3

def _soft(value: float, penalty: float) -> float:
    return math.copysign(max(abs(value) - penalty, 0.0), value)

"""Source fragment inserted identically in four methods; never run locally."""

import hashlib as _lasso_hashlib
import time as _lasso_time

LAST_LASSO_PRECISION = []
_LASSO_CURVATURE_CACHE = None


def _lasso_array_sha256(value):
    return _lasso_hashlib.sha256(value.tobytes()).hexdigest()


def _lasso_curvature(gram, score, nodewise):
    """Bind a full certificate to bytes, or verify an exact principal minor."""
    global _LASSO_CURVATURE_CACHE
    symmetric = (gram + gram.T) * 0.5
    if nodewise:
        if _LASSO_CURVATURE_CACHE is None:
            raise ArithmeticError('nodewise fit has no parent curvature certificate')
        parent = _LASSO_CURVATURE_CACHE['gram_snapshot']
        if parent.shape != (len(score) + 1, len(score) + 1):
            raise ArithmeticError('nodewise parent shape differs')
        for target in range(len(parent)):
            first = 1 if target == 0 else 0
            if parent[first, target] != score[0]:
                continue
            keep = np.arange(len(parent)) != target
            if (np.array_equal(score, parent[keep, target])
                    and np.array_equal(gram, parent[np.ix_(keep, keep)])):
                certificate = dict(_LASSO_CURVATURE_CACHE['certificate'])
                certificate.update(origin='exact_principal_minor', principal_target=int(target))
                return symmetric, certificate
        raise ArithmeticError('nodewise Gram/score do not match a certified parent principal minor')
    dimension = len(gram)
    shift = 0.0075
    shifted = symmetric - shift * np.eye(dimension)
    factor = np.linalg.cholesky(shifted)
    residual = shifted - factor @ factor.T
    norm = lambda value: float(np.max(np.sum(np.abs(value), axis=1)))
    magnitude = max(1.0, norm(symmetric), norm(np.abs(factor) @ np.abs(factor).T), shift)
    margin = 64.0 * float(np.finfo(np.float64).eps) * dimension * magnitude
    residual_bound = norm(residual) + margin
    lower = float(shift - residual_bound)
    if not math.isfinite(lower) or lower <= 0.0:
        raise ArithmeticError('positive curvature was not certified')
    snapshot = gram.copy()
    snapshot.setflags(write=False)
    certificate = {
        'origin': 'full_gram', 'principal_target': None, 'shift': shift,
        'lower_bound': lower, 'residual_norm_inf': norm(residual), 'rounding_margin': margin,
        'raw_asymmetry_norm_inf': norm(gram - gram.T),
        'parent_gram_sha256': _lasso_array_sha256(snapshot),
    }
    _LASSO_CURVATURE_CACHE = {'gram_snapshot': snapshot, 'certificate': certificate}
    return symmetric, dict(certificate)


def _lasso_precision(symmetric, score, coef, penalty, curvature):
    """The fixed public diagnostic's KKT/gap targets, using a fresh product."""
    gradient = symmetric @ coef - score
    active = coef != 0.0
    residual = np.where(active, gradient + penalty * np.sign(coef),
                        np.sign(gradient) * np.maximum(np.abs(gradient) - penalty, 0.0))
    magnitude = np.abs(symmetric) @ np.abs(coef) + np.abs(score) + penalty
    margin = 64.0 * float(np.finfo(np.float64).eps) * len(coef) * np.maximum(1.0, magnitude)
    upper = np.abs(residual) + margin
    lower = np.maximum(np.abs(residual) - margin, 0.0)
    norm_upper = float(np.linalg.norm(upper))
    quadratic = 0.5 * float(coef @ symmetric @ coef)
    linear = float(score @ coef)
    regularizer = penalty * float(np.sum(np.abs(coef)))
    scale = max(abs(quadratic) + abs(linear) + regularizer,
                penalty * penalty / float(np.max(np.diag(symmetric))))
    gap_upper = norm_upper * norm_upper / (2.0 * curvature)
    kkt_relative_upper = float(np.max(upper)) / penalty
    relative_gap_upper = gap_upper / scale
    kkt_pass = bool(kkt_relative_upper <= 1e-4)
    gap_pass = bool(relative_gap_upper <= 1e-6)
    values = {
        'kkt_linf': float(np.max(np.abs(residual))),
        'kkt_relative_lower': float(np.max(lower)) / penalty,
        'kkt_relative_upper': kkt_relative_upper,
        'objective_scale': scale, 'objective_gap_upper_bound': gap_upper,
        'relative_objective_gap_upper_bound': relative_gap_upper,
        'coefficient_l2_error_upper_bound': norm_upper / curvature,
        'kkt_tolerance_certified': kkt_pass, 'objective_tolerance_certified': gap_pass,
        'precision_certified': bool(kkt_pass and gap_pass),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise ArithmeticError('nonfinite Lasso precision diagnostic')
    return values


def _lasso_gram(gram: np.ndarray, score: np.ndarray, penalty: float, iterations: int=180) -> np.ndarray:
    global _LASSO_CURVATURE_CACHE, LAST_LASSO_PRECISION
    # The frozen four solve bodies begin with main budget 220; the only 140
    # calls are L1 nodewise principals. A new main replaces the bounded cache.
    nodewise = iterations == 140
    if not nodewise:
        _LASSO_CURVATURE_CACHE = None
        LAST_LASSO_PRECISION = []
    initial_started = _lasso_time.perf_counter()
    p = len(score)
    coef = np.zeros(p)
    fitted = np.zeros(p)
    diagonal = np.maximum(np.diag(gram), 1e-08)
    order = np.argsort(-np.abs(score), kind='stable')
    initial_sweeps = 0
    initial_stopped_by_change = False
    for _ in range(iterations):
        initial_sweeps += 1
        change = 0.0
        for j in order:
            old = coef[j]
            partial = score[j] - (fitted[j] - diagonal[j] * old)
            new = _soft(float(partial), penalty) / diagonal[j]
            delta = new - old
            if delta:
                coef[j] = new
                fitted += gram[:, j] * delta
                change = max(change, abs(delta))
        if change < 2e-07:
            initial_stopped_by_change = True
            break
    initial_cd_wall = _lasso_time.perf_counter() - initial_started
    initial_sha256 = _lasso_array_sha256(coef)
    certificate_started = _lasso_time.perf_counter()
    symmetric, certificate = _lasso_curvature(gram, score, nodewise)
    certificate_wall = _lasso_time.perf_counter() - certificate_started
    check_started = _lasso_time.perf_counter()
    state = _lasso_precision(symmetric, score, coef, penalty, certificate['lower_bound'])
    check_wall = _lasso_time.perf_counter() - check_started
    initial_state = dict(state)
    checkpoints = [{'extra_sweeps': 0, **state}]
    extra_sweeps = 0
    extra_cap = 4 * iterations
    extra_cd_wall = 0.0
    while not state['precision_certified'] and extra_sweeps < extra_cap:
        continuation_started = _lasso_time.perf_counter()
        # Keep the original, unrepaired-again Gram path. The symmetric part
        # is used only by the objective/KKT certificate, never by CD updates.
        fitted = gram @ coef
        block = min(40, extra_cap - extra_sweeps)
        for _ in range(block):
            for j in order:
                old = coef[j]
                partial = score[j] - (fitted[j] - diagonal[j] * old)
                new = _soft(float(partial), penalty) / diagonal[j]
                delta = new - old
                if delta:
                    coef[j] = new
                    fitted += gram[:, j] * delta
        extra_sweeps += block
        extra_cd_wall += _lasso_time.perf_counter() - continuation_started
        check_started = _lasso_time.perf_counter()
        state = _lasso_precision(symmetric, score, coef, penalty, certificate['lower_bound'])
        check_wall += _lasso_time.perf_counter() - check_started
        checkpoints.append({'extra_sweeps': extra_sweeps, **state})
    final_sha256 = _lasso_array_sha256(coef)
    if initial_state['precision_certified'] and final_sha256 != initial_sha256:
        raise ArithmeticError('an initially certified coefficient array changed')
    LAST_LASSO_PRECISION.append({
        'iteration_budget': int(iterations), 'initial_sweeps': int(initial_sweeps),
        'initial_stopped_by_change': bool(initial_stopped_by_change),
        'extra_sweep_cap': int(extra_cap), 'extra_sweeps': int(extra_sweeps),
        'total_sweeps': int(initial_sweeps + extra_sweeps), 'checkpoint_block': 40,
        'initial_precision': initial_state, 'final_precision': state,
        'status': 'CERTIFIED' if state['precision_certified'] else 'UNCERTIFIED_AT_CAP',
        'initial_beta_sha256': initial_sha256, 'final_beta_sha256': final_sha256,
        'curvature': certificate, 'checkpoints': checkpoints,
        'initial_cd_wall_sec': initial_cd_wall, 'extra_cd_wall_sec': extra_cd_wall,
        'curvature_acquisition_wall_sec': certificate_wall, 'precision_checks_wall_sec': check_wall,
    })
    return coef

def _propensities(raw: np.ndarray, observed: np.ndarray) -> np.ndarray:
    if SCIENTIFIC_LEVEL == 1:
        return np.ones_like(raw)
    anchors = raw[:, :3]
    scale = np.maximum(np.std(anchors, axis=0), 0.25)
    a = np.clip((anchors - np.mean(anchors, axis=0)) / scale, -3.0, 3.0)
    features = np.column_stack((np.ones(len(a)), a, a[:, 0] * a[:, 1], a[:, 2] ** 2, np.tanh(a[:, 0] - 0.6 * a[:, 1])))
    ridge = 0.08 * np.eye(features.shape[1])
    ridge[0, 0] = 0.0
    inverse = np.linalg.pinv(features.T @ features + ridge)
    fitted = features @ (inverse @ features.T @ observed.astype(float))
    probability = np.clip(fitted, 0.35, 0.98)
    probability[:, :3] = 1.0
    return probability

def _moments(instance, cutoff=6.0):
    global LAST_DIAGNOSTICS
    raw = np.asarray(instance['x'], dtype=float)
    observed = np.asarray(instance['observed'], dtype=bool)
    y = np.asarray(instance['y'], dtype=float)
    available = np.where(observed, raw, np.nan)
    location = np.nanmedian(available, axis=0)
    scale = np.maximum(1.4826 * np.nanmedian(np.abs(available - location), axis=0), 0.25)
    raw = np.where(observed, np.clip(raw, location - cutoff * scale, location + cutoff * scale), 0.0)
    y_location = float(np.median(y))
    y_scale = max(1.4826 * float(np.median(np.abs(y - y_location))), 0.25)
    y = y_location + np.clip(y - y_location, -6.0 * y_scale, 6.0 * y_scale)
    propensity = _propensities(raw, observed)
    weighted = observed / propensity
    center = np.sum(weighted * raw, axis=0) / np.maximum(np.sum(weighted, axis=0), 1.0)
    centered = raw - center
    pseudo = weighted * centered
    y_centered = y - float(np.mean(y))
    n = len(y)
    raw_gram = pseudo.T @ pseudo / n
    np.fill_diagonal(raw_gram, np.sum(weighted * centered ** 2, axis=0) / n)
    raw_gram = (raw_gram + raw_gram.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(raw_gram)
    gram = eigenvectors * np.maximum(eigenvalues, 0.015) @ eigenvectors.T
    score = pseudo.T @ y_centered / n
    LAST_DIAGNOSTICS = {'median_observed_scale': float(np.median(scale)), 'cutoff': cutoff}
    return (centered, observed, propensity, pseudo, y_centered, gram, score, raw_gram)

def _contrast_matrix(instance: dict, p: int):
    matrix = np.zeros((len(instance['contrasts']), p))
    targets = set()
    for row, contrast in enumerate(instance['contrasts']):
        indices = np.asarray(contrast['indices'], dtype=int)
        matrix[row, indices] = np.asarray(contrast['weights'], dtype=float)
        targets.update((int(x) for x in indices))
    return (matrix, sorted(targets))

def _nodewise_direction(gram: np.ndarray, target: int, penalty: float) -> np.ndarray:
    p = len(gram)
    keep = np.arange(p) != target
    gamma = _lasso_gram(gram[np.ix_(keep, keep)], gram[keep, target], penalty, 140)
    direction = np.zeros(p)
    direction[target] = 1.0
    direction[keep] = -gamma
    tau = float(direction @ gram[:, target])
    tau = max(tau, 0.04)
    return direction / tau

def _nodewise_parent_solve(instance: dict, seed: int, config: dict) -> dict:
    config = {'main_penalty_multiplier': 1.1, 'node_penalty_multiplier': 1.05, 'inflation': 1.8} | config
    config = {'clip_multiplier': 6.0, 'inflation': 1.0} | config
    del seed
    centered, observed, propensity, pseudo, y, gram, score, raw_gram = _moments(instance)
    n, p = pseudo.shape
    contrast, targets = _contrast_matrix(instance, p)
    main_multiplier = float(config.get('main_penalty_multiplier', 1.1))
    node_multiplier = float(config.get('node_penalty_multiplier', 1.05))
    beta = _lasso_gram(gram, score, main_multiplier * math.sqrt(math.log(p) / n), 220)
    directions = np.stack([_nodewise_direction(gram, j, node_multiplier * math.sqrt(math.log(p) / n)) for j in targets])
    correction = score - raw_gram @ beta
    debiased = beta[targets] + directions @ correction
    target_position = {column: index for index, column in enumerate(targets)}
    transform = np.zeros((len(contrast), len(targets)))
    for row in range(len(contrast)):
        for column in np.flatnonzero(contrast[row]):
            transform[row, target_position[int(column)]] = contrast[row, column]
    center = transform @ debiased
    linear = pseudo @ beta
    diagonal_fix = observed * centered ** 2 / propensity - pseudo ** 2
    moments = pseudo * y[:, None] - pseudo * linear[:, None] - diagonal_fix * beta[None, :]
    influence = moments @ directions.T @ transform.T
    projected_scores = influence.copy()
    influence -= np.mean(influence, axis=0)
    standard_error = np.sqrt(np.maximum(np.sum(influence ** 2, axis=0), 1e-12)) / n
    critical = NormalDist().inv_cdf(1.0 - float(instance['alpha']) / (2.0 * len(contrast)))
    inflation = 1.85
    half = critical * inflation * standard_error
    _parent_endpoints = {'lower': (center - half).tolist(), 'upper': (center + half).tolist()}
    return beta, targets, transform, projected_scores, critical, inflation


def _psi(value: np.ndarray) -> np.ndarray:
    return np.sign(value) * np.log1p(np.abs(value) + value * value / 2.0)


def _psi_prime(value: np.ndarray) -> np.ndarray:
    absolute = np.abs(value)
    return (1.0 + absolute) / (1.0 + absolute + value * value / 2.0)


def _catoni_aggregate(projected_scores: np.ndarray) -> dict:
    """Aggregate columns with 64 fixed root rounds and joint-scale influence."""
    q = np.asarray(projected_scores, dtype=float)
    if q.ndim != 2 or min(q.shape) == 0 or not np.all(np.isfinite(q)):
        raise ArithmeticError('finite nonempty score matrix required')
    n, k = q.shape
    ell = math.log(2 * k)
    b = 1.0 - 2.0 * ell / n
    if n <= 2.0 * ell or b <= 0.0:
        raise ArithmeticError('Catoni scale sample-size condition failed')
    eps = np.finfo(float).eps
    constant = np.all(q == q[0], axis=0)
    active = ~constant
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        qbar = np.mean(q, axis=0)
        mu = qbar.copy()
        centered = q - qbar
        v0 = np.zeros(k)
        vhat = np.zeros(k)
        tau = np.zeros(k)
        t = np.zeros_like(q)
        root = np.zeros(k)
        initial_lo, initial_hi = np.zeros(k), np.zeros(k)
        final_lo, final_hi = np.zeros(k), np.zeros(k)
        root_residual = np.zeros(k)
        root_tolerance = np.full(k, 512.0 * eps)
        A, B = np.ones(k), np.zeros(k)
        H, scale_influence = np.zeros_like(q), np.zeros_like(q)
        weights = np.ones_like(q)
        bound = math.sqrt(2.0 * ell * b * (n - 1) / n)
        if np.any(active):
            squared = centered[:, active] ** 2
            v0[active] = np.mean(squared, axis=0)
            vhat[active] = np.sum(squared, axis=0) / (n - 1)
            if not all(np.all(np.isfinite(value)) and np.all(value > 0.0)
                       for value in (v0[active], vhat[active])):
                raise ArithmeticError('nonconstant score variance is not finite positive')
            tau[active] = np.sqrt(n * vhat[active] / (2.0 * ell * b))
            if not np.all(np.isfinite(tau[active])) or np.any(tau[active] <= 0.0):
                raise ArithmeticError('nonconstant score scale is not finite positive')
            t[:, active] = centered[:, active] / tau[active]
            standardized = t[:, active]
            if np.max(np.abs(standardized)) > bound + 512.0 * eps * max(1.0, bound):
                raise ArithmeticError('standardized data bound failed')
            lo, hi = np.min(standardized, axis=0), np.max(standardized, axis=0)
            initial_lo[active], initial_hi[active] = lo, hi
            for _ in range(64):
                mid = lo + (hi - lo) / 2.0
                value = np.mean(_psi(standardized - mid), axis=0)
                lo = np.where(value >= 0.0, mid, lo)
                hi = np.where(value <= 0.0, mid, hi)
            root[active] = lo + (hi - lo) / 2.0
            final_lo[active], final_hi[active] = lo, hi
            mu[active] = qbar[active] + tau[active] * root[active]
            u = standardized - root[active]
            if np.max(np.abs(u)) > 2.0 * bound + 512.0 * eps * max(1.0, 2.0 * bound):
                raise ArithmeticError('standardized score argument bound failed')
            psi = _psi(u)
            derivative = _psi_prime(u)
            root_residual[active] = np.mean(psi, axis=0)
            root_tolerance[active] = 512.0 * eps * np.maximum(1.0, np.mean(np.abs(psi), axis=0))
            if np.any(np.abs(root_residual[active]) > root_tolerance[active]):
                raise ArithmeticError('Catoni root residual failed')
            A[active] = np.mean(derivative, axis=0)
            B[active] = np.mean(psi - u * derivative, axis=0)
            if not np.all(np.isfinite(A[active])) or np.any(A[active] <= 0.0):
                raise ArithmeticError('Catoni location derivative is not finite positive')
            scale_term = (B[active] / 2.0) * (squared / v0[active] - 1.0)
            multiplier = tau[active] / A[active]
            scale_influence[:, active] = multiplier * scale_term
            H[:, active] = multiplier * (psi + scale_term)
            weights[:, active] = np.divide(psi, u, out=np.ones_like(u), where=u != 0.0)
        H_centered = H - np.mean(H, axis=0)
        influence_sum_squares = np.sum(H_centered ** 2, axis=0)
        standard_errors = np.sqrt(np.maximum(influence_sum_squares, 1e-12)) / n
    result = {
        'qbar': qbar, 'mu': mu, 'v0': v0, 'vhat': vhat, 'tau': tau,
        't': t, 'root': root, 'root_degenerate': constant,
        'initial_lo': initial_lo, 'initial_hi': initial_hi,
        'final_lo': final_lo, 'final_hi': final_hi,
        'root_residual': root_residual, 'root_tolerance': root_tolerance,
        'A': A, 'B': B, 'H': H, 'H_centered': H_centered,
        'scale_influence': scale_influence, 'score_weights': weights,
        'influence_sum_squares': influence_sum_squares, 'standard_errors': standard_errors,
    }
    if not all(np.all(np.isfinite(value)) for value in result.values()):
        raise ArithmeticError('nonfinite Catoni aggregation result')
    return result


SHARED_PRECISION_BINDING = {'helper_sha256': 'fdd80710d3fb86294dc16e02d1a490e064a5c218234f8f2bc5394a4395d3e627', 'pilot_readback_sha256': '86921d210ada5d3fc0f300c1570f920c9d3a8a3cc670e46f94dd1e9cdfa2de44', 'root_admission_sha256': '86921d210ada5d3fc0f300c1570f920c9d3a8a3cc670e46f94dd1e9cdfa2de44', 'scope': 'all_three_humans_and_candidate', 'source_manifest_sha256': '8c148f52bbfb0e855ba7161b80342d190d9d77e0de2fea0b10e96a2122fa3d69', 'status': 'ROOT_ACCEPTED'}


def solve(instance: dict, seed: int, config: dict) -> dict:
    if SHARED_PRECISION_BINDING is None:
        raise RuntimeError("shared-precision source and admission are unbound")
    if config != {}:
        raise ValueError("the fixed nodewise Catoni recipe requires the empty configuration")
    beta, targets, transform, parent_scores, critical, inflation = _nodewise_parent_solve(instance, seed, {})
    projected_scores = parent_scores.copy()
    aggregation = _catoni_aggregate(projected_scores)
    centers = transform @ beta[targets] + aggregation["mu"]
    standard_errors = aggregation["standard_errors"]
    half_width = critical * inflation * standard_errors
    if not all(np.all(np.isfinite(value)) for value in (centers, standard_errors, half_width)):
        raise ArithmeticError("nonfinite nodewise Catoni intervals")
    return {"lower": (centers - half_width).tolist(), "upper": (centers + half_width).tolist()}
