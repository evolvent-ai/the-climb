"""Identify orthogonal warp directions using mixed responses to multiple probes."""

from __future__ import annotations

import numpy as np

from .impulses import transform
from .ridge import log_curves, terms
from .spectral_field import nullspace, scattering


class Ring:
    def __init__(self, problem, groups, rows, rhs, source_ids, parameters):
        self.problem = problem
        self.groups = groups
        self.rows = rows
        self.rhs = rhs
        self.center = problem.origin.copy()
        self.radius = problem.upper - self.center - 0.008
        cfg = problem.config
        span = cfg.get("ring_span", 4.28)
        bias = cfg.get("ring_bias", 0.78)
        count = cfg.get("ring_points", 7)
        times = np.arange(count) * (2 * np.pi / count)
        self.weights = np.exp(3j * times)
        plane = cfg.get("cubic_channels", 0)
        unit = np.column_stack([np.cos(times), np.sin(times)])
        if plane >= 3:
            phi = np.arange(3) * 2.0 * np.pi / 3.0 + 0.44
            inside = np.c_[np.cos(phi), np.sin(phi)] * 0.51
            unit = np.row_stack([unit, inside[: min(3, plane - 1)]])
            count = len(unit)
            u, v = unit.T
            low = np.column_stack([u**0, u, v, u * u, u * v, v * v])
            self.weights = np.linalg.qr(low, mode="complete")[0][:, 6:].T
        strobes = np.zeros((count, len(self.center)))
        self.activity = []
        self.boxes = {}
        for pos, par in zip(source_ids, parameters):
            idx = groups[pos]
            row = rows[pos][0]
            alpha, cut, _ = par
            peak = span * ((1.0 - bias) * row / max(abs(row)) + bias * np.sign(row))
            hi = row @ peak
            perp = peak - row * hi
            lo = hi - np.min((span + np.sign(row) * peak) / np.maximum(abs(row), 1e-90))
            self.center[idx] = perp
            low = transform(lo - cut, alpha)[0]
            high = transform(hi - cut, alpha)[0]
            low += (high - low) * cfg.get("ring_trim", 0.0)
            phase = problem.rng.uniform(-np.pi, np.pi)
            targets = low + (high - low) * (
                0.5 + 0.5 * (unit @ np.array([np.cos(phase), -np.sin(phase)]))
            )
            a = np.full(count, lo - cut)
            b = np.full(count, hi - cut)
            for _ in range(57):
                mid = 0.5 * (a + b)
                above = transform(mid, alpha)[0] > targets
                a = np.where(above, a, mid)
                b = np.where(above, mid, b)
            strobes[:, idx] = ((a + b) * 0.5 + cut)[:, None] * row
            self.radius[idx] -= np.max(abs(perp + strobes[:, idx]), axis=0)
            self.activity.append((high - low) * np.linalg.norm(row * problem.axis[idx]))
            self.boxes[pos] = (
                problem.lower[idx] + 0.004 - np.min(strobes[:, idx], axis=0),
                problem.upper[idx] - 0.004 - np.max(strobes[:, idx], axis=0),
                row,
            )
        self.strobes = strobes

    def measure(self, x):
        grads = np.stack([self.problem.grad(x + stroke) for stroke in self.strobes])
        return self.weights @ (grads - grads[0])

    def scatter(self, pos, idx, frame, rng, amp=1.0):
        scale = rng.uniform(0.72, 1.7)
        if pos not in self.boxes:
            return self.center[idx] + amp * scattering(frame, self.radius[idx] * 0.995, rng, scale)
        low, high, row = self.boxes[pos]
        target = 0.5 * (low + high) + rng.uniform(-1.0, 1.0, len(idx)) * (high - low) * rng.uniform(
            0.72, 1.95
        )
        base = self.center[idx]
        if len(frame) == len(idx) - 1:
            left = -32.0
            right = 32.0
            while np.clip(target - left * row, low, high) @ row < 0 and left > -1000000000000.0:
                left *= 2.0
            while np.clip(target - right * row, low, high) @ row > 0 and right < 1000000000000.0:
                right *= 2.0
            for _ in range(44):
                mid = 0.5 * (left + right)
                z = np.clip(target - mid * row, low, high)
                if z @ row > 0.0:
                    left = mid
                else:
                    right = mid
            v = target - 0.5 * (left + right) * row
            y = np.clip(v, low, high)
            return base + amp * (y - row * (y @ row) - base)
        v = frame.T @ (frame @ (target - base))
        for _ in range(24):
            v = frame.T @ (frame @ (np.clip(base + v, low, high) - base))
        ratio = np.where(
            v > 0, (high - base) / np.maximum(v, 1e-80), (low - base) / np.minimum(v, -1e-80)
        )
        weight = max(0.0, min(1.0, np.min(ratio)))
        return base + amp * weight * v


def phase_axes(values, center=True):
    size = values.shape[1]
    if size < 2:
        return np.eye(size)
    g = values - np.mean(values, axis=0) if center else values
    full = np.hstack((g.real, g.imag))
    u, s, _ = np.linalg.svd(full, full_matrices=False)
    active = min(size, len(s))
    scaled = u[:, :active].T @ g / np.maximum(s[:active], s[0] * 1e-09 + 1e-75)[:, None] ** 0.65
    cov = scaled.T @ scaled
    left, sv, right = np.linalg.svd(cov, full_matrices=True)
    op = left @ right
    ev, vec = np.linalg.eig(0.5 * (op + op.T))
    angle = np.angle((vec * vec).sum(axis=0)) * 0.5
    real = (vec * np.exp(-1j * angle)).real.T
    return real / np.maximum(1e-60, np.linalg.norm(real, axis=1))[:, None]


def fitting(rows, points, values, iterations=8):
    if not len(rows):
        return (rows, np.array([]), np.array([]), np.array([]))
    data = rows @ points.T
    obs = rows @ values.T
    amplitude = np.mean(obs, axis=1)
    phase = np.conj(amplitude) / np.maximum(1e-100, abs(amplitude))
    scalar = (obs * phase[:, None]).real
    sign, cut, alpha, gain, risk = log_curves(data, scalar)
    r = rows * sign[:, None]
    gain = gain / phase * sign
    scale = np.maximum(abs(gain), np.max(abs(obs), axis=1) * 1e-09 + 1e-90)
    gain /= scale
    count, size = r.shape
    damp = np.full(count, 1e-05)

    def evaluate(r, cut, alpha, gain, derivative):
        arg = r @ points.T - cut[:, None]
        first, second = terms(arg)
        aa = alpha[:, None]
        exp = np.exp(first * aa)
        sl = 1.0 + second * aa
        shape = exp * sl
        res = r @ values.T / scale[:, None] - gain[:, None] * shape
        w = 1.0 / np.maximum(0.5, np.sqrt(shape))
        if not derivative:
            return np.mean(abs(res * w) ** 2, axis=1)
        t = np.maximum(arg, 1e-12)
        log = np.log(t)
        diff = (
            np.where(
                arg > 0, aa * exp / np.sqrt(t) * ((1.0 + 0.5 * log) * sl + 1.0 + 0.25 * log), 0.0
            )
            * gain[:, None]
        )
        jac = values / scale[:, None, None] - diff[:, :, None] * points
        jac -= jac @ r[:, :, None] * r[:, None, :]
        ca = exp * (first * sl + second)
        jac = (
            np.concatenate(
                (
                    jac,
                    diff[:, :, None],
                    (-gain[:, None] * ca)[:, :, None],
                    -shape[:, :, None],
                    -1j * shape[:, :, None],
                ),
                axis=2,
            )
            * w[:, :, None]
        )
        res = res * w
        return (
            np.concatenate((res.real, res.imag), axis=1),
            np.concatenate((jac.real, jac.imag), axis=1),
        )

    for _ in range(iterations):
        res, jac = evaluate(r, cut, alpha, gain, True)
        jt = jac.transpose(0, 2, 1)
        gram = jt @ jac
        ix = np.arange(size + 4)
        gram[:, ix, ix] += (1e-12 + damp[:, None]) * np.maximum(1e-09, gram[:, ix, ix]) + 1e-13
        diff = np.linalg.solve(gram, -jt @ res[:, :, None])[:, :, 0]
        diff /= np.maximum(
            1.0,
            abs(diff[:, size, None]) / 0.5 + np.linalg.norm(diff[:, :size], axis=1)[:, None] / 0.12,
        )
        nr = r + diff[:, :size] - np.sum(diff[:, :size] * r, axis=1)[:, None] * r
        nr /= np.maximum(1e-80, np.linalg.norm(nr, axis=1))[:, None]
        nc = np.clip(cut + diff[:, size], -12.0, 12.0)
        na = np.clip(alpha + diff[:, size + 1], 1e-08, 0.505)
        ng = gain + diff[:, size + 2] + 1j * diff[:, size + 3]
        good = evaluate(nr, nc, na, ng, False) < np.sum(res**2, axis=1) / len(points)
        r = np.where(good[:, None], nr, r)
        cut = np.where(good, nc, cut)
        alpha = np.where(good, na, alpha)
        gain = np.where(good, ng, gain)
        damp = np.where(good, np.maximum(1e-10, damp * 0.22), np.minimum(100000000.0, damp * 6.0))
    arg = r @ points.T - cut[:, None]
    var = np.std(r @ values.T, axis=1) / scale
    loss = np.sqrt(evaluate(r, cut, alpha, gain, False)) / np.maximum(1e-20, var)
    hits = np.sum(arg > 0.035, axis=1)
    loss = np.maximum(loss, np.where(hits < 3, 1.0, np.where(hits < 5, 0.004, 0.0)))
    return (r, cut, alpha, loss)


class RingModel:
    def __init__(self, field):
        self.field = field
        self.problem = field.problem
        self.groups = field.groups
        self.rows = [list(mat) for mat in field.rows]
        self.rhs = [list(v) for v in field.rhs]
        self.preknown = list(map(len, self.rows))
        self.errors = [[0.0] * len(mat) for mat in self.rows]
        self.alphas = [[0.0] * len(mat) for mat in self.rows]
        self.X = []
        self.G = []

    def collect(self, count, focus=0.004):
        rng = self.problem.rng
        fields = []
        for pos, (idx, mat, err) in enumerate(zip(self.groups, self.rows, self.errors)):
            pre = self.preknown[pos]
            fixed = np.array(mat).reshape(-1, len(idx))
            accurate = fixed[np.array(err) < focus]
            fields.append((nullspace(accurate, len(idx)), nullspace(fixed[:pre], len(idx))))
        for _ in range(count):
            x = self.field.center.copy()
            for pos, (idx, (sub, free)) in enumerate(zip(self.groups, fields)):
                frame = sub if len(sub) and rng.uniform() < 0.73 else free
                x[idx] = self.field.scatter(pos, idx, frame, rng)
            self.X.append(x)
            self.G.append(self.field.measure(x))

    def estimate(self, previous=2e-05, threshold=0.16, steps=8):
        X = np.stack(self.X)
        G = np.stack(self.G)
        if G.ndim == 3:
            from .axis_fit import solve_axes

            cfg = self.problem.config
            opts = dict(
                cfg,
                pencils=True,
                load_reps=cfg.get("plane_reps", 2),
                load_fit=steps,
                pencil_tries=cfg.get("plane_tries", 3),
            )
            for k, idx in enumerate(self.groups):
                frame = nullspace(self.rows[k], len(idx))
                entries = solve_axes(X[:, idx], G[:, :, idx], frame, self.problem.rng, opts)
                for row, b, a, e in entries:
                    if e > threshold:
                        continue
                    for dest, value in zip(
                        (self.rows, self.rhs, self.alphas, self.errors), (row, b, a, e)
                    ):
                        dest[k].append(value)
            return
        for k, idx in enumerate(self.groups):
            mat = np.array(self.rows[k]).reshape(-1, len(idx))
            keep = np.asarray(self.errors[k]) < previous
            frozen = mat[keep]
            frame = nullspace(frozen, len(idx))
            candidates = [row for row in mat[~keep] if np.linalg.norm(frame @ row) > 0.98]
            parts = [
                list(frozen),
                list(np.array(self.rhs[k])[keep]),
                list(np.array(self.alphas[k])[keep]),
                list(np.array(self.errors[k])[keep]),
            ]
            if len(frame):
                x = X[:, idx] @ frame.T
                y = G[:, idx] @ frame.T
                axes = phase_axes(y)
                candidates = np.array(candidates).reshape(-1, len(idx)) @ frame.T
                if len(candidates):
                    axes = np.vstack((axes, candidates))
                r, cut, alpha, loss = fitting(axes, x, y, steps)
                for j in np.argsort(loss):
                    if loss[j] > threshold:
                        break
                    row = r[j] @ frame
                    if abs(cut[j]) > 9.5 or (
                        parts[0] and np.max(abs(np.array(parts[0]) @ row)) > 0.085
                    ):
                        continue
                    for part, val in zip(parts, (row, cut[j], alpha[j], loss[j])):
                        part.append(val)
            self.rows[k], self.rhs[k], self.alphas[k], self.errors[k] = parts

    def refit(self, steps=8):
        X = np.stack(self.X)
        G = np.stack(self.G)
        if G.ndim == 3 or not steps:
            return
        for k, idx in enumerate(self.groups):
            pre = self.preknown[k]
            mat = np.array(self.rows[k]).reshape(-1, len(idx))
            frame = nullspace(mat[:pre], len(idx))
            rows = mat[pre:] @ frame.T
            if not len(rows):
                continue
            rr, cut, alpha, loss = fitting(rows, X[:, idx] @ frame.T, G[:, idx] @ frame.T, steps)
            good = np.array(self.errors[k][pre:]) * 1.05 + 1e-12 > loss
            for dest in np.flatnonzero(good):
                place = pre + dest
                self.rows[k][place] = rr[dest] @ frame
                self.rhs[k][place] = cut[dest]
                self.alphas[k][place] = alpha[dest]
                self.errors[k][place] = loss[dest]


def clean_actuators(problem, groups, choices, model):
    from .impulses import calibrate_rows
    from .tomography import Zoom

    base = problem.origin.copy()
    move = np.zeros_like(base)
    zoom = Zoom()
    pending = {}
    for pos, entry in choices:
        idx = groups[pos]
        row = model.rows[pos][entry]
        value = model.rhs[pos][entry]
        point = row * value
        for _ in range(14):
            point = np.clip(point, -4.6, 4.6)
            point += (value - point @ row) * row
        base[idx] = point
        move[idx] = row * problem.config.get("clean_step", 0.0045)
        pending[pos] = row
    for stage in range(problem.config.get("clean_rounds", 7)):
        if not pending:
            break
        obs = np.stack([problem.grad(base + jj * move) for jj in range(-4, 5)])
        for pos, old in list(pending.items()):
            idx = groups[pos]
            step = np.linalg.norm(move[idx])
            loc, row, conf, side = zoom.fit(obs[:, idx], max(1e-16, step))
            if (
                abs(loc) > 2.886
                or conf < (0.855 if stage == 0 else 0.95 if stage < 3 else 0.985)
                or abs(old @ row) < (0.9 if stage == 0 else 0.96)
            ):
                pending.pop(pos)
                move[idx] = 0.0
                continue
            base[idx] += loc * move[idx]
            row *= np.sign(row @ move[idx]) * side
            pending[pos] = row
            move[idx] = max(1e-12, step * 0.105) * row
    indices = list(pending)
    rows = [pending[pos] for pos in indices]
    rhs = [row @ base[groups[pos]] for row, pos in zip(rows, indices)]
    if not indices:
        return ([], [], [], [])
    pars = calibrate_rows(problem, [groups[pos] for pos in indices], rows, rhs)
    return (indices, rows, rhs, pars)


def repump(rec):
    p = rec.problem
    cfg = p.config
    groups = rec.groups
    rng = p.rng
    trusted = cfg.get("repump_cut", 1.8e-05)
    scored = []
    for pos, (idx, mat, cut, alpha, err) in enumerate(
        zip(groups, rec.rows, rec.rhs, rec.alphas, rec.errors)
    ):
        if not mat or rec.preknown[pos]:
            continue
        rows = np.array(mat)
        err = np.array(err)
        cut = np.array(cut)
        alpha = np.array(alpha)
        xval = 4.85 * np.sum(abs(rows), axis=1) - cut
        project = transform(xval, alpha)[0]
        score = project * np.linalg.norm(rows * p.axis[idx], axis=1)
        elig = (abs(cut) < 6.0) & (err < 0.025) & (alpha > 0.015)
        if not elig.any():
            continue
        high = np.max(score[elig])
        candidates = np.flatnonzero(elig & (score > high * 0.25))
        best = candidates[np.argmax(score[candidates] / (1.0 + err[candidates] * 1800.0))]
        complete = np.sum(err < trusted) / len(idx)
        score = score[best] ** 0.45 * (0.1 + complete) ** 3.5
        scored.append((score * rng.uniform(0.88, 1.12), pos, best))
    target = cfg.get("repump_number", min(45, max(4, int(np.ceil(len(groups) * 0.19)))))
    choices = [(pos, entry) for _, pos, entry in sorted(scored, reverse=True)[:target]]
    if len(choices) < 2:
        return None
    indices, arows, arhs, pars = clean_actuators(p, groups, choices, rec)
    if len(indices) < 2:
        return None
    amap = {pos: i for i, pos in enumerate(indices)}
    oldsrc = {pos: ent for pos, ent in choices}
    frozen = []
    offsets = []
    coeffs = []
    risks = []
    seeds = []
    for pos, (idx, mat, cut, alpha, err) in enumerate(
        zip(groups, rec.rows, rec.rhs, rec.alphas, rec.errors)
    ):
        mat = np.array(mat).reshape(-1, len(idx))
        err = np.array(err)
        cut = np.array(cut)
        alpha = np.array(alpha)
        keep = (err < trusted) & (abs(cut) < 9.0)
        free = ~keep
        rows = []
        vals = []
        aa = []
        ee = []
        if pos in amap:
            ent = oldsrc[pos]
            keep[ent] = False
            free[ent] = False
            slot = amap[pos]
            rows.append(arows[slot])
            vals.append(arhs[slot])
            aa.append(pars[slot][0])
            ee.append(0.0)
        rows.extend(mat[keep])
        vals.extend(cut[keep])
        aa.extend(alpha[keep])
        ee.extend(err[keep])
        frozen.append(rows)
        offsets.append(vals)
        coeffs.append(aa)
        risks.append(ee)
        seeds.append((mat[free], cut[free], alpha[free], err[free]))
    save = dict(p.config)
    p.config = {
        **cfg,
        "ring_bias": cfg.get("second_bias", 0.98),
        "ring_span": cfg.get("second_span", 4.8),
    }
    field = Ring(p, groups, frozen, offsets, indices, pars)
    p.config = save
    model = RingModel(field)
    model.alphas = coeffs
    model.errors = risks
    for pos, seed in enumerate(seeds):
        for array, vals in zip([model.rows, model.rhs, model.alphas, model.errors], seed):
            array[pos].extend(vals)
    return model


def update_free(rec, count, iters=9):
    rng = rec.problem.rng
    meta = []
    for k, idx in enumerate(rec.groups):
        mat = np.array(rec.rows[k]).reshape(-1, len(idx))
        pre = rec.preknown[k]
        free = nullspace(mat[:pre], len(idx))
        meta.append((free, mat[pre:] @ free.T))
    waves = []
    positions = []
    for i in range(count):
        x = rec.field.center.copy()
        for k, (idx, (frame, _)) in enumerate(zip(rec.groups, meta)):
            if len(frame):
                amplitude = rng.uniform(0.035, 0.995) if len(frame) < 6 or i % 3 == 0 else 1.0
                x[idx] = rec.field.scatter(k, idx, frame, rng, amplitude)
        positions.append(x)
        waves.append(rec.field.measure(x))
    X = np.stack(positions)
    G = np.stack(waves)
    if G.ndim == 3:
        from .axis_fit import solve_axes
        from .levy_model import merge

        cfg = rec.problem.config
        opts = dict(
            cfg, pencils=True, load_reps=cfg.get("plane_refine", 2), load_fit=iters, pencil_tries=2
        )
        for k, (idx, (frame, guesses)) in enumerate(zip(rec.groups, meta)):
            if not len(frame):
                continue
            pre = rec.preknown[k]
            prior = list(zip(rec.rows[k], rec.rhs[k], rec.alphas[k], rec.errors[k]))
            entries = solve_axes(X[:, idx], G[:, :, idx], frame, rng, opts)
            combined = prior[:pre] + merge(prior[pre:], entries, 0.095)
            for col, array in enumerate((rec.rows, rec.rhs, rec.alphas, rec.errors)):
                array[k] = [v[col] for v in combined]
        rec.X = positions
        rec.G = waves
        return
    for k, (idx, (frame, guesses)) in enumerate(zip(rec.groups, meta)):
        if not len(frame):
            continue
        x = X[:, idx] @ frame.T
        y = G[:, idx] @ frame.T
        axes = phase_axes(y)
        if len(guesses):
            axes = np.vstack((axes, guesses))
        r, b, a, err = fitting(axes, x, y, iters)
        pre = rec.preknown[k]
        parts = [
            [val for val in array[k][:pre]] for array in (rec.rows, rec.rhs, rec.alphas, rec.errors)
        ]
        new = []
        for j in np.argsort(err):
            if err[j] > 0.09:
                break
            row = r[j] @ frame
            if abs(b[j]) > 9.0 or (new and np.max(abs(np.array(new) @ row)) > 0.09):
                continue
            new.append(row)
            for part, val in zip(parts, (row, b[j], a[j], err[j])):
                part.append(val)
        for dest in range(pre, len(rec.rows[k])):
            prev = rec.rows[k][dest]
            value = rec.rhs[k][dest]
            quality = rec.errors[k][dest]
            if quality < 0.02 and (not new or np.max(abs(np.array(new) @ prev)) < 0.085):
                for part, val in zip(parts, (prev, value, rec.alphas[k][dest], quality)):
                    part.append(val)
        rec.rows[k], rec.rhs[k], rec.alphas[k], rec.errors[k] = parts
    rec.X = positions
    rec.G = waves
