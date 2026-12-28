"""Estimate the warped Levy center by fitting measured cross-block responses."""

from __future__ import annotations

import time

import numpy as np

from .chirps import Controls, acquisitions, physical_chirps, plan_chirps
from .impulses import calibrate_rows, transform
from .interferometer import estimate, filtered_fields, transmission
from .operator_model import learn_block
from .spectral_field import nullspace
from .warp_groups import detect


def controls(problem):
    prior = getattr(problem, "sources", None)
    old = problem.config
    if prior is not None and len(prior[0]) >= old.get("partial_min", 99999):
        problem.config = dict(
            old,
            finder_passes=0,
            finder_traces=old.get("rough_traces", 6),
            finder_length=old.get("rough_length", 36),
        )
    try:
        groups, rows, cuts = detect(problem, prior)
    finally:
        problem.config = old
    valid = [k for k, block in enumerate(rows) if len(block)]
    params = (
        list(prior[3])
        if prior is not None and len(valid) == len(prior[0])
        else calibrate_rows(
            problem,
            [groups[k] for k in valid],
            [rows[k][0] for k in valid],
            [cuts[k][0] for k in valid],
        )
        if valid
        else []
    )
    alphas = [[] for idx in groups]
    for k, (alpha, cut, err) in zip(valid, params):
        alphas[k] = [alpha]
        cuts[k][0] = cut
    return Controls(problem, groups, rows, cuts, alphas)


def sample_on_plane(rng, rows, dim, count):
    pts = np.clip(
        rng.uniform(-1.0, 1.0, (count, dim)) * rng.uniform(5.7, 10.4, (count, 1)), -4.95, 4.95
    )
    if len(rows):
        mat = np.asarray(rows)
        for _ in range(10):
            pts = np.clip(pts - pts @ mat.T @ mat, -4.95, 4.95)
        pts -= pts @ mat.T @ mat
    return pts / np.maximum(1.0, np.max(abs(pts), axis=1) / 4.99)[:, None]


def initial_rows(sys):
    return [
        [(np.asarray(row), b, a, 1e-10) for row, b, a in zip(rr, bb, aa)]
        for rr, bb, aa in zip(sys.rows, sys.rhs, sys.alphas)
    ]


def merge(bank, entries, threshold=0.26):
    keep = []
    for row, b, a, err in sorted(list(bank) + list(entries), key=lambda z: z[3]):
        if err >= threshold or abs(b) > 9.0 or (not np.isfinite(err)):
            continue
        if not keep or np.max(abs(np.stack([e[0] for e in keep]) @ row)) < 0.16:
            keep.append((row, b, a, err))
        if len(keep) >= len(row):
            break
    return keep


def boot(sys):
    p = sys.problem
    cfg = p.config
    rng = p.rng
    groups = sys.groups
    n = len(p.origin)
    bank = initial_rows(sys)
    mode = cfg.get("cone_rays", "both")
    lines = []
    if mode in ("both", "warp"):
        lines += plan_chirps(sys, 1)
    if mode in ("both", "axis"):
        lines += physical_chirps(sys, 1)
    active = {k for line in lines for k in (line.source, line.pump)}
    pool = sorted(
        (k for k in sys.valid if k not in active), key=lambda k: (len(groups[k]), rng.random())
    )[: cfg.get("cone_groups", 9)]
    if not pool or not lines:
        return bank
    labels = np.zeros(len(groups), int)
    labels[pool] = 1
    count = cfg.get("cone_count", 37 if n < 5000 else 30)
    train = cfg.get("cone_train", 12 if n < 5000 else 9)
    steps = cfg.get("cone_steps", 15 if n < 5000 else 12)
    fold = np.zeros(count, int)
    x = np.zeros((count, n))
    fields = []
    for k in pool:
        idx = groups[k]
        x[:, idx] = sample_on_plane(rng, sys.rows[k], len(idx), count)
    for line in lines:
        y = acquisitions(sys, line, x, labels, fold, train, steps, cfg.get("degree", 5))
        ref, pred, valid = transmission(sys, line, y, train, labels, fold)
        fields.append(filtered_fields(sys, line, y, pred, valid, train, labels, fold))
    fits = estimate(sys, x, fields, labels, fold)
    for k in pool:
        bank[k] = merge(bank[k], fits[k])
    return bank


def anchor(bank, rng, randomize=0.0, radius=1.08):
    rows = np.stack([z[0] for z in bank])
    cuts = np.array([z[1] for z in bank]) - radius
    pt = rng.normal(size=rows.shape[1]) * randomize
    for _ in range(95):
        pt = np.clip(pt + np.minimum(0.0, cuts - rows @ pt) @ rows, -4.65, 4.65)
    return pt


def find_anchor(sys, bank, limit, avoid=()):
    from .cone_search import seek

    return seek(sys, bank, limit, avoid)


def plan_inputs(sys, count, nt, folds):
    p = sys.problem
    rng = p.rng
    groups = sys.groups
    labels = rng.permutation(len(groups)) % folds
    fold = rng.permutation(count) % folds
    x = np.zeros((nt + count, len(p.origin)))
    for k, idx in enumerate(groups):
        rows = sys.rows[k]
        v = sample_on_plane(rng, rows, len(idx), count)
        x[nt:, idx] = v * (labels[k] != fold)[:, None]
        if len(rows):
            mat = np.array(rows)
            trial = rng.uniform(-1.0, 1.0, (nt, len(rows))) * (4.9 / np.max(abs(mat), axis=1)) @ mat
            x[:nt, idx] = trial / np.maximum(1.0, np.max(abs(trial), axis=1) / 4.98)[:, None]
    return (x, labels, fold)


class Bridge:
    def __init__(self, sys, k, anchor, left, right):
        self.sys = sys
        self.src = k
        self.anchor = anchor
        self.left = left
        self.right = right

    def read(self, x):
        sys = self.sys
        p = sys.problem
        pt = x.copy()
        idx = sys.groups[self.src]
        raw = []
        for a in self.left:
            part = []
            for b in self.right:
                pt[idx] = self.anchor + a + b
                part.append(p.grad(pt))
            raw.append(part)
        raw = np.array(raw)
        mixed = raw[1:, 1:] - raw[1:, :1] - raw[:1, 1:] + raw[:1, :1]
        return (mixed.reshape(-1, len(pt)), np.sqrt(np.mean(raw**2, axis=(0, 1))))


def images(sys, model, x, nt, labels, fold):
    ys = []
    bg = []
    src = model.src
    groups = sys.groups
    for it, pt in enumerate(x):
        y, raw = model.read(pt)
        bg.append(raw)
        if it < nt:
            for k in sys.valid:
                if k == src:
                    continue
                idx = groups[k]
                r = np.asarray(sys.rows[k])
                b = np.asarray(sys.rhs[k])
                a = np.asarray(sys.alphas[k])
                ratio = transform(-b, a)[1] / transform(r @ pt[idx] - b, a)[1]
                y[:, idx] += y[:, idx] @ r.T * (ratio - 1.0) @ r
        ys.append(y)
    y = np.stack(ys)
    bg = np.mean(bg, axis=0)
    ns, m, n = y.shape
    pred = np.zeros_like(y)
    valerr = np.zeros((len(np.unique(fold)), len(groups)))
    levels = np.zeros(len(groups))
    known = [y[:, :, groups[src]]]
    train = y[:nt].reshape(nt * m, n)
    held = max(2, nt // 5)
    tr0 = train[held * m :]
    for k, idx in enumerate(groups):
        if k != src and len(sys.rows[k]):
            known.append(y[:, :, idx] @ np.array(sys.rows[k]).T)
        levels[k] = np.linalg.norm(train[:, idx]) / max(
            1e-85, np.sqrt(len(train)) * np.linalg.norm(bg[idx])
        )
    for f in np.unique(fold):
        sensors = known + [y[:, :, groups[k]] for k in sys.valid if k != src and labels[k] == f]
        ref = np.concatenate(sensors, axis=2)
        tr = ref[:nt].reshape(nt * m, -1)
        test = nt + np.flatnonzero(fold == f)
        te = ref[test].reshape(len(test) * m, -1)
        sizes = np.linalg.norm(tr, axis=0)
        scale = np.maximum(sizes, np.max(sizes) * 1e-09 + 1e-85) ** 0.88
        tr /= scale
        te /= scale

        def predict(d, q, target):
            u, s, v = np.linalg.svd(d, full_matrices=False)
            keep = s > s[0] * 2e-09
            return q @ v[keep].T / s[keep] @ u[:, keep].T @ target

        validation = predict(tr[held * m :], tr[: held * m], tr0)
        err = validation - train[: held * m]
        pred[test] = predict(tr, te, train).reshape(len(test), m, n)
        for k, idx in enumerate(groups):
            valerr[f, k] = np.linalg.norm(err[:, idx]) / max(
                1e-85, np.linalg.norm(train[: held * m, idx])
            )
    return (y[nt:], pred[nt:], levels, np.median(valerr, axis=0))


def recover(sys, bank, x, y, pred, energy, err, labels, fold, src):
    p = sys.problem
    cfg = p.config
    n = len(p.origin)
    rng = p.rng
    for k in rng.permutation(len(sys.groups)):
        if k == src or energy[k] < 6e-11 or err[k] > 0.085:
            continue
        if time.monotonic() > p.deadline - 1.0:
            break
        idx = sys.groups[k]
        keep = labels[k] != fold
        frame = nullspace(np.array(sys.rows[k]).reshape(-1, len(idx)), len(idx))
        prev = [e[0] for e in bank[k] if e[3] > 2e-10]
        opts = cfg if n < 5000 else dict(cfg, op_rounds=2, op_factor=1.1, op_iters=7)
        entries = learn_block(
            x[keep][:, idx], [(y[keep][:, :, idx], pred[keep][:, :, idx])], frame, rng, opts, prev
        )
        bank[k] = merge(bank[k], entries)


def vectors(bank):
    return tuple(([[z[col] for z in block] for block in bank] for col in range(4)))


def solve(problem):
    from .manifold import finish
    from .warp_opt import polished, solve_ripple

    p = problem
    cfg = dict(p.config)
    n = len(p.origin)
    if n >= 5000:
        cfg.update(cfg.get("large_levy", {}))
    p.config = cfg
    cfg.setdefault("ray_trials", 3)
    cfg.setdefault("bank_pairs", 5)
    cfg.setdefault("finder_passes", 1)
    cfg.setdefault("finder_traces", 3)
    cfg.setdefault("finder_length", 36)
    sys = controls(p)
    if len(sys.valid) < 3:
        return solve_ripple(p, sys.groups, [])
    source = None
    bank = None
    if n >= cfg.get("disjoint_min", 99999):
        from .disjoint import learn, locate

        if cfg.get("scout", False):
            from .pairscout import locate as scouting

            quick = cfg.get("scout_pre", 0)
            pair = locate(sys, quick) if quick else None
            if pair is None:
                pair = scouting(sys, cfg.get("disjoint_trials", 15))
        else:
            pair = locate(sys, cfg.get("disjoint_trials", 15))
        bank = initial_rows(sys)
        if pair is not None:
            a, b, _ = pair
            bank[b] = learn(sys, a, b)
            source = find_anchor(sys, bank, cfg.get("disjoint_cert", 112))
    if source is None and cfg.get("null_boot", False):
        from .null_modes import bootstrap

        bank, source = bootstrap(sys)
    if (
        source is None
        and (bank is None or p.budget - p.calls > cfg.get("boot_min", 1470))
        and (not cfg.get("null_boot", False))
    ):
        bank = boot(sys)
        source = find_anchor(sys, bank, cfg.get("cert_budget", 224 if n < 5000 else 112))
    if source is None:
        return solve_ripple(p, sys.groups, [])
    if n >= cfg.get("tap_min_dim", 99999):
        from .outgoing import solve as outgoing_solve

        return outgoing_solve(sys, bank, source)
    point = p.best_x.copy()
    used = []
    for round_no in range(3):
        left = p.budget - p.calls
        reserve = 275 if n < 5000 else 140
        if left < reserve + 265:
            break
        shape = cfg.get("bridge_shape", (3, 3) if n < 5000 else (2, 3))
        cost = shape[0] * shape[1]
        tries = min(8, max(3, (left - reserve) // 120))
        train = min(20 if n < 5000 else 15, max(10, (left - reserve) // (cost * 4)))
        count = min(74 if n < 5000 else 64, (left - reserve - 16 * tries) // cost - train)
        if count < 25:
            break
        from .bridge_pick import pick

        model = pick(sys, source, bank, shape, tries, round_no > 0)
        if model is None:
            break
        x, labels, fold = plan_inputs(sys, count, train, 5 if n < 5000 else 6)
        y, pred, energy, err = images(sys, model, x, train, labels, fold)
        recover(sys, bank, x[train:], y, pred, energy, err, labels, fold, source[0])
        rr, bb, aa, ee = vectors(bank)
        point = polished(p, sys.groups, rr, bb, ee, 0.0009, point, 65 if n < 5000 else 35)
        used.append(source[0])
        left = p.budget - p.calls
        if (
            sum((np.count_nonzero(np.array(e) < 0.001) for e in ee)) > 0.984 * n
            or left < reserve + 345
        ):
            break
        alt = find_anchor(sys, bank, min(112, (left - reserve) // 8), used)
        if alt is not None:
            source = alt
    rr, bb, aa, ee = vectors(bank)
    point = polished(p, sys.groups, rr, bb, ee, 0.0015, point, 100)
    return finish(p, sys.groups, rr, bb, aa, ee, start=point)
