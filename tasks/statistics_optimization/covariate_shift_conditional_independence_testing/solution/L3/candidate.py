"""Source-assisted conditional randomization under covariate shift.

Learn relative X scales on source rows alone. Condition on those rows and
on the weighted target exposure projection and residual length. The test
is exact for correct fixed scales and Gaussian innovations in the declared
basis, and approximate when the source estimate is used.
"""

import numpy as np


def _designs(z, n):
    """Use the entire public nonlinear route, adding cosines for Y only."""
    left, right = np.triu_indices(min(z.shape[1], 6), k=1)
    x = np.column_stack(
        (np.ones(len(z)), z, z[:, :12] ** 2, np.sin(z[:, :8]), z[:, left] * z[:, right])
    )
    y = np.column_stack((x[:n], np.cos(z[:n])))
    # Each univariate term inherits a main effect. Other terms map to zero.
    j = np.arange(1, z.shape[1] + 1)
    parent = np.r_[0, j, j[:12], j[:8], np.zeros(len(left), dtype=int), j]
    for design in (x, y):
        design /= np.maximum(np.linalg.norm(design, axis=0), 1e-12)
    return x, y, parent


def _basis(design):
    u, singular, _ = np.linalg.svd(design, full_matrices=False)
    return u[:, singular > singular[0] * np.finfo(float).eps * max(design.shape)]


def _leverage(q):
    return np.einsum("ij,ij->i", q, q)


def _screen(design, values, d, parent, scale_axes=()):
    """Test curvature after main effects, retaining residual degrees of freedom."""
    n, width = design.shape
    q = _basis(design[:, :d + 1])
    df = n - q.shape[1]
    if df < 1:
        return None
    error = values - q @ (q.T @ values)
    leverage = _leverage(q)
    terms = design[:, d + 1:]
    terms = terms - q @ (q.T @ terms)
    # Extra search penalty for terms outside the estimated scale model.
    outside = ~np.isin(parent[d + 1:width], scale_axes)
    penalty = np.log(n) + outside * np.log1p(terms.shape[1])
    required = -np.expm1(-penalty / n)
    selected = []
    for _ in range(min(df - 1, terms.shape[1])):
        square = np.einsum("ij,ij->j", terms, terms)
        gain = (terms.T @ error) ** 2 / np.maximum(square, 1e-15)
        gain[square < 1e-15] = 0
        j = np.argmax(gain / required)
        if gain[j] <= required[j] * (error @ error):
            break
        v = terms[:, j] / np.sqrt(square[j])
        error -= v * (v @ error)
        leverage += v**2
        terms -= np.outer(v, v @ terms)
        selected.append(j + d + 1)

    extra = np.asarray(selected, dtype=int)
    sigma = np.linalg.norm(error) / np.sqrt(df - len(extra))
    inverse = np.linalg.pinv(design[:, np.r_[0:d + 1, extra]])[1:d + 1]
    se = sigma * np.linalg.norm(inverse, axis=1)
    return (inverse @ values / np.maximum(se, 1e-15)) ** 2, extra, error, leverage


def _joint(a, b, x, y, d, parent, axes_x, axes_y):
    """Use pooled weighted cross-products for the final sparse location fit."""
    rx = _screen(a, x, d, parent, axes_x)
    ry = _screen(b, y, d, parent, axes_y)
    if rx is None or ry is None:
        return None
    tx, ix = rx[:2]
    ty, iy = ry[:2]
    main = np.flatnonzero(tx + ty > np.log(len(x) * len(y))) + 1
    keep = np.union1d(main, parent[np.r_[0, ix, iy]])

    def fit(design, values, extra):
        q = _basis(design[:, np.r_[keep, extra]])
        return q, values - q @ (q.T @ values)

    return fit(a, x, ix), fit(b, y, iy)


def _scale(design, values, train_z, z, parent):
    """Fit log scale on one population without using the other response."""
    m, d = train_z.shape
    pilot = _screen(design, values, d, parent)
    unit = np.ones(len(z)), np.empty(0, dtype=int)
    if pilot is None:
        return unit
    _, extra, error, leverage = pilot
    square = error**2 / np.maximum(1 - leverage, 0.05)
    if square.mean() <= np.finfo(float).eps * np.mean(values**2):
        return unit
    square /= square.mean()
    spread = np.column_stack((np.abs(train_z), train_z))
    center = spread.mean(axis=0)
    spread -= center
    # Normalize the scale score by at least the Gaussian fourth-moment variance.
    t = spread.T @ (square - 1) / np.maximum(np.linalg.norm(spread, axis=0), 1e-15)
    evidence = t**2 / max(2, square.var())
    axes = np.arange(2 * d) % d + 1
    outside = ~np.isin(axes, parent[extra])
    penalty = np.log(m) + outside * np.log(2 * d)
    idx = np.flatnonzero(evidence > penalty)
    if not len(idx):
        return unit

    features = np.column_stack((np.ones(m), spread[:, idx]))
    shrink = 1 - 1 / evidence[idx]
    log_scale = np.zeros(m)
    for _ in range(3):
        working = log_scale + 0.5 * (square * np.exp(-2 * log_scale) - 1)
        coef = np.linalg.lstsq(features, working, rcond=None)[0]
        coef[1:] *= shrink
        log_scale = np.clip(features @ coef, -1, 1)
    query = np.column_stack((np.abs(z), z)) - center
    scale = np.exp(np.clip(coef[0] + query[:, idx] @ coef[1:], -1, 1))
    return scale, np.unique(axes[idx])


def _extend(a, b, parent, z, source_x):
    """Screen one extra quadratic term using the fixed source sample only."""
    n = len(b)
    q = _basis(a[n:])
    error = source_x - q @ (q.T @ source_x)
    left, right = np.triu_indices(z.shape[1])
    terms = z[n:, left] * z[n:, right]
    terms /= np.maximum(np.linalg.norm(terms, axis=0), 1e-12)
    terms -= q @ (q.T @ terms)
    norm2 = np.einsum("ij,ij->j", terms, terms)
    gain = (terms.T @ error) ** 2 / np.maximum(norm2, 1e-15)
    gain[norm2 < 1e-15] = 0
    j = np.argmax(gain)
    penalty = np.log(len(error) * len(left))
    if gain[j] * (len(error) - q.shape[1]) <= penalty * (error @ error):
        return a, b, parent
    feature = z[:, left[j]] * z[:, right[j]]
    feature /= max(np.linalg.norm(feature), 1e-12)
    width = a.shape[1]
    return (
        np.column_stack((a, feature)),
        np.insert(b, width, feature[:n], axis=1),
        np.insert(parent, width, 0),
    )


def _rotate(design, x, sparse_error, rng):
    """Rotate target rows only. Keep the entire source sample fixed."""
    q = _basis(design)
    df = len(x) - q.shape[1]
    error = x - q @ (q.T @ x)
    length = np.linalg.norm(error)
    if df < 1 or length <= 1e-10 * np.linalg.norm(x):
        return None
    draws = rng.standard_normal((2047, len(x)))
    draws -= (draws @ q) @ q.T
    draws *= (length / np.maximum(np.linalg.norm(draws, axis=1), 1e-15))[:, None]
    draws += sparse_error - error
    return np.vstack((sparse_error, draws)) * (np.sqrt(df) / length)


def _statistic(draws, leverage, sy, qy, ey):
    """Studentize partial associations and calibrate their maximum jointly."""
    magnitude = np.abs(draws)
    # Pool all rows, including the observation, to estimate a typical radius.
    # Account for fitted-location shrinkage and smooth by its uncertainty.
    fraction = np.sqrt(max(1 - leverage.mean(), 1e-12))
    radius = (magnitude.mean() + np.median(magnitude)) / (2 * fraction)
    bandwidth = np.sqrt(np.pi / 2 * np.maximum(leverage, 1e-10))
    radial = 0.5 * np.tanh((magnitude - radius) / bandwidth)
    # Favor contrasts with less spread at the same slope. Use the standard
    # deviations for Gaussian innovations and a balanced binary contrast.
    contrasts = (
        (draws, 1.0),
        (draws**2, np.sqrt(2.0)),
        (np.sign(draws) * np.sqrt(magnitude), (2 / np.pi) ** 0.25),
        (radial, 0.5),
    )
    statistic = np.zeros(len(draws))
    for feature, spread in contrasts:
        weighted = feature / sy
        information = _leverage(weighted) - _leverage(weighted @ qy)
        score = np.abs(weighted @ ey) / np.sqrt(np.maximum(information, 1e-12))
        statistic = np.maximum(statistic, score / spread)
    return statistic


def _prepare(z, source_x, y):
    """All scale and dictionary choices are fixed before seeing target X."""
    n = len(y)
    a, b, parent = _designs(z, n)
    sx, axes_x = _scale(a[n:], source_x, z[n:], z, parent)
    sy, axes_y = _scale(b, y, z[:n], z[:n], parent)
    a, b, parent = _extend(a, b, parent, z, source_x)
    return a / sx[:, None], b / sy[:, None], sx, sy, parent, axes_x, axes_y


def solve(instance: dict, seed: int, config: dict, generator) -> dict:
    """Learn X|Z using both populations and test dependence on target rows."""
    source, target = instance["source"], instance["target"]
    z = np.vstack((target["z"], source["z"]), dtype=float)
    x = np.concatenate((target["x"], source["x"]), dtype=float)
    y = np.asarray(target["y"], dtype=float)
    n, d = len(y), z.shape[1]
    if np.ptp(x[:n]) == 0 or np.ptp(y) == 0:
        return {"p_value": 1.0}

    a, b, sx, sy, parent, axes_x, axes_y = _prepare(z, x[n:], y)
    x, y = x / sx, y / sy
    joint = _joint(a, b, x, y, d, parent, axes_x, axes_y)
    if joint is None:
        return {"p_value": 1.0}
    (qx, ex), (qy, ey) = joint
    if np.linalg.norm(ey) <= 1e-10 * np.linalg.norm(y):
        return {"p_value": 1.0}

    rng = np.random.default_rng(seed)
    draws = _rotate(a[:n], x[:n], ex[:n], rng)
    if draws is None:
        return {"p_value": 1.0}
    scores = _statistic(draws, _leverage(qx[:n]), sy, qy, ey)
    if not np.all(np.isfinite(scores)):
        return {"p_value": 1.0}
    # Include the observed score and count all ties against rejection.
    return {"p_value": float(np.count_nonzero(scores >= scores[0]) / len(scores))}
