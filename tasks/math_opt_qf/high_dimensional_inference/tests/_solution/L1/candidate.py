"""Frozen minimum_variance task adaptation with simultaneous intervals.
Uses observed data only. Published primitives and task adaptations are
identified in the accompanying method metadata; empirical calibration
does not supply a whole-model-class finite-sample coverage theorem."""
from __future__ import annotations
import math
from scipy.optimize import fmin_l_bfgs_b
from scipy.linalg import cho_factor, cho_solve
LAST_DIAGNOSTICS = {}
from statistics import NormalDist
import numpy as np
LEVEL = 2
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
LAST_DIAGNOSTICS = []

"""Fixed continuation for the same Gram-Lasso dual; original G certificates."""


def _minimum_variance_finite(arrays, scalars):
    if (not all(np.all(np.isfinite(value)) for value in arrays)
            or not all(math.isfinite(float(value)) for value in scalars)):
        raise ArithmeticError('nonfinite minimum-variance certificate')


def _minimum_variance_certificate(gram, contrast, penalty, factor, dual):
    fitted = gram @ dual
    feasible_score = np.clip(fitted, contrast - penalty, contrast + penalty)
    primal = cho_solve(factor, feasible_score, check_finite=False)
    primal_objective = float(primal @ feasible_score) / 2.0
    dual_objective = float(contrast @ dual - penalty * np.sum(np.abs(dual)) - dual @ fitted / 2.0)
    gap = primal_objective - dual_objective
    tolerance = 1e-05 * max(1.0, primal_objective)
    feasibility = float(np.max(np.abs(gram @ primal - contrast)))
    _minimum_variance_finite(
        (dual, contrast, fitted, feasible_score, primal),
        (penalty, primal_objective, dual_objective, gap, tolerance, feasibility),
    )
    if feasibility > penalty + 1e-08 or gap < -1e-07:
        raise ArithmeticError('minimum-variance feasibility or weak-duality violation')
    return primal, {
        'primal_objective': primal_objective, 'dual_objective': dual_objective,
        'absolute_gap': gap, 'tolerance': tolerance,
        'maximum_constraint_residual': feasibility, 'constraint_bound': penalty,
    }


def _minimum_variance_cd(gram, contrast, penalty, factor, dual, initial_certificate):
    """Mutate the failed L-BFGS-B dual; certify only with fresh original-G products."""
    import time
    started = time.monotonic()
    _minimum_variance_finite((gram, contrast, dual), (penalty, *initial_certificate.values()))
    if (initial_certificate['absolute_gap'] <= initial_certificate['tolerance']
            or initial_certificate['absolute_gap'] <= 0.0
            or initial_certificate['maximum_constraint_residual'] > penalty + 1e-08
            or initial_certificate['absolute_gap'] < -1e-07):
        raise ArithmeticError('minimum-variance continuation precondition failed')
    symmetric = (gram + gram.T) * 0.5
    diagonal = np.diag(symmetric)
    _minimum_variance_finite((symmetric, diagonal), ())
    if penalty < 0.0 or np.any(diagonal <= 0.0):
        raise ArithmeticError('minimum-variance coordinate curvature is not positive')
    residual_s = symmetric @ dual
    _minimum_variance_finite((residual_s,), ())
    checkpoint_count = 0
    for sweep in range(1, 1001):
        for coordinate in range(len(dual)):
            old = float(dual[coordinate])
            partial = float(contrast[coordinate]) - (
                float(residual_s[coordinate]) - float(diagonal[coordinate]) * old)
            updated = math.copysign(max(abs(partial) - penalty, 0.0), partial) / float(diagonal[coordinate])
            change = updated - old
            _minimum_variance_finite((), (partial, updated, change))
            if change != 0.0:
                dual[coordinate] = updated
                residual_s += symmetric[:, coordinate] * change
        _minimum_variance_finite((dual, residual_s), ())
        if sweep % 20 == 0 or sweep == 1000:
            residual_s = symmetric @ dual
            _minimum_variance_finite((residual_s,), ())
            primal, certificate = _minimum_variance_certificate(gram, contrast, penalty, factor, dual)
            checkpoint_count += 1
            if certificate['absolute_gap'] <= certificate['tolerance']:
                return primal, certificate, {
                    'kind': 'cyclic_dual_coordinate_descent_from_split_lbfgsb',
                    'sweeps': sweep, 'maximum_sweeps': 1000, 'checkpoint_interval': 20,
                    'checkpoint_count': checkpoint_count,
                    'initial_certificate': dict(initial_certificate),
                    'wall_sec': time.monotonic() - started,
                }
    gap = certificate['absolute_gap']
    tolerance = certificate['tolerance']
    raise ArithmeticError(f'minimum-variance direction not converged after fixed continuation: gap={gap}, tolerance={tolerance}')


def minimum_variance(gram, contrast, penalty, factor):
    """Solve the smooth split-variable Gram-Lasso dual with certified recovery."""
    dimension = len(contrast)

    def objective(split):
        direction = split[:dimension] - split[dimension:]
        product = gram @ direction
        value = float(direction @ product) / 2.0 - float(contrast @ direction) + penalty * float(np.sum(split))
        gradient = product - contrast
        return (value, np.concatenate((gradient + penalty, -gradient + penalty)))
    split, _, optimizer = fmin_l_bfgs_b(objective, np.zeros(2 * dimension), bounds=[(0.0, None)] * (2 * dimension), pgtol=1e-07, factr=1.0, maxiter=2000, maxfun=6000, maxls=50)
    dual = split[:dimension] - split[dimension:]
    fitted = gram @ dual
    feasible_score = np.clip(fitted, contrast - penalty, contrast + penalty)
    primal = cho_solve(factor, feasible_score, check_finite=False)
    primal_objective = float(primal @ feasible_score) / 2.0
    dual_objective = float(contrast @ dual - penalty * np.sum(np.abs(dual)) - dual @ fitted / 2.0)
    gap = primal_objective - dual_objective
    tolerance = 1e-05 * max(1.0, primal_objective)
    feasibility = float(np.max(np.abs(gram @ primal - contrast)))
    _minimum_variance_finite(
        (dual, contrast, fitted, feasible_score, primal),
        (penalty, primal_objective, dual_objective, gap, tolerance, feasibility),
    )
    if feasibility > penalty + 1e-08 or gap < -1e-07:
        raise ArithmeticError('minimum-variance feasibility or weak-duality violation')
    if gap > tolerance:
        initial_certificate = {
            'primal_objective': primal_objective, 'dual_objective': dual_objective,
            'absolute_gap': gap, 'tolerance': tolerance,
            'maximum_constraint_residual': feasibility, 'constraint_bound': penalty,
        }
        primal, certificate, continuation = _minimum_variance_cd(
            gram, contrast, penalty, factor, dual, initial_certificate)
        return (primal, {
            'iterations': int(optimizer['nit']), 'function_evaluations': int(optimizer['funcalls']),
            **certificate, 'optimizer_status': str(optimizer['task']), 'continuation': continuation,
        })
    return (primal, {'iterations': int(optimizer['nit']), 'function_evaluations': int(optimizer['funcalls']), 'primal_objective': primal_objective, 'dual_objective': dual_objective, 'absolute_gap': gap, 'tolerance': tolerance, 'maximum_constraint_residual': feasibility, 'constraint_bound': penalty, 'optimizer_status': str(optimizer['task'])})

def solve(instance, seed, config):
    config = {'main_penalty_multiplier': 1.1, 'direction_penalty_multiplier': 1.4, 'inflation': 3.15} | config
    global LAST_DIAGNOSTICS
    del seed
    centered, observed, propensity, pseudo, y, gram, score, raw_gram = _moments(instance)
    n, p = pseudo.shape
    contrasts, targets = _contrast_matrix(instance, p)
    rate = math.sqrt(math.log(p) / n)
    beta = _lasso_gram(gram, score, float(config.get('main_penalty_multiplier', 1.1)) * rate, 220)
    factor = cho_factor(gram, check_finite=False)
    basis = np.eye(p)[targets]
    solved = [minimum_variance(gram, coordinate, float(config.get('direction_penalty_multiplier', 0.5)) * rate, factor) for coordinate in basis]
    coordinate_directions = np.stack([direction for direction, _ in solved])
    directions = contrasts[:, targets] @ coordinate_directions
    LAST_DIAGNOSTICS = [{**diagnostic, 'target': target, 'raw_moment_coherence': float(np.max(np.abs(raw_gram @ direction - coordinate))), 'stabilized_coherence': float(np.max(np.abs(gram @ direction - coordinate)))} for target, coordinate, (direction, diagnostic) in zip(targets, basis, solved, strict=True)]
    centers = contrasts @ beta + directions @ (score - raw_gram @ beta)
    diagonal_fix = observed * centered ** 2 / propensity - pseudo ** 2
    moments = pseudo * (y - pseudo @ beta)[:, None] - diagonal_fix * beta[None, :]
    influence = moments @ directions.T
    influence -= np.mean(influence, axis=0)
    standard_errors = np.sqrt(np.maximum(np.sum(influence ** 2, axis=0), 1e-12)) / n
    critical = NormalDist().inv_cdf(1.0 - float(instance['alpha']) / (2.0 * len(contrasts)))
    half_width = critical * float(config.get('inflation', 1.0)) * standard_errors
    return {'lower': (centers - half_width).tolist(), 'upper': (centers + half_width).tolist()}
