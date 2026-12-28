"""Fit block coordinates and recover directed interactions from gradient differences."""

from __future__ import annotations

import numpy as np


class Coordinates:
    def __init__(self, groups, matrices, diagonal):
        self.diagonal = diagonal
        self.widths = []
        for width in sorted(set(map(len, groups))):
            selected = [index for index, group in enumerate(groups) if len(group) == width]
            ids = np.stack([groups[index] for index in selected])
            blocks = np.stack([matrices[index] for index in selected])
            self.widths.append((ids, blocks))

    def rotate(self, vector, transpose=False):
        result = np.zeros_like(vector)
        for ids, blocks in self.widths:
            result[ids] = np.einsum(
                "bji,bj->bi" if transpose else "bij,bj->bi", blocks, vector[ids]
            )
        return result

    def forward(self, x):
        return self.rotate(self.diagonal * x)

    def inverse(self, y):
        return self.rotate(y, True) / self.diagonal

    def gradient(self, grad):
        return self.rotate(grad / self.diagonal)


def recover_basis(problem, groups, family):
    rng = problem.rng
    origin = problem.origin
    vectors = [
        rng.uniform(-1.8, 1.8, len(origin))
        for _ in range(problem.config.get("moments", 2) if family == "quartic" else 2)
    ]
    points = [origin] + [sign * vec for vec in vectors for sign in (1, -1)]
    sizes = np.array(list(map(len, groups)))
    blockcols = [np.zeros((len(vectors), len(idx), len(idx))) for idx in groups]
    if family == "rosen":
        zero = [problem.grad(base) for base in points]
    for col in range(max(sizes)):
        direction = np.zeros_like(origin)
        selected = [idx[col] for idx in groups if len(idx) > col]
        if family == "rosen":
            direction[selected] = 1.0
            deriv = np.stack(
                [problem.grad(base + direction) - offset for base, offset in zip(points, zero)]
            )
        else:
            direction[selected] = 0.0004 / np.maximum(0.05, problem.axis[selected])
            far = np.stack(
                [problem.grad(base + direction) - problem.grad(base - direction) for base in points]
            )
            deriv = far * 0.5
        products = deriv[1::2] + deriv[2::2] - 2 * deriv[0]
        for idx, tensor in zip(groups, blockcols):
            if len(idx) > col:
                tensor[:, :, col] = products[:, idx] / direction[idx[col]]
    diagonal = np.zeros_like(origin)
    rotations = []
    for ids, tensor in zip(groups, blockcols):
        axes = problem.axis[ids]
        tensor = (
            (tensor + np.swapaxes(tensor, 1, 2)) * 0.5 / axes[None, :, None] / axes[None, None, :]
        )
        tensor /= np.max(abs(tensor), axis=(1, 2))[:, None, None] + 1e-100
        upper = np.triu_indices(len(ids), 1)
        constraints = []
        for idx in range(1, len(tensor)):
            prod = (
                tensor[0][upper[0], :] * tensor[idx][upper[1], :]
                - tensor[idx][upper[0], :] * tensor[0][upper[1], :]
            )
            constraints.append(prod)
        mat = np.vstack(constraints)
        weights = 1 / np.maximum(np.linalg.norm(mat, axis=0), 1e-35)
        _, _, right = np.linalg.svd(mat * weights, full_matrices=False)
        invaxis = np.sqrt(np.maximum(1e-35, abs(right[-1] * weights)))
        invaxis /= np.median(invaxis)
        diag = axes / invaxis
        diagonal[ids] = diag
        tensor = tensor * invaxis[None, :, None] * invaxis[None, None, :]
        vals, basis = np.linalg.eigh(tensor[0] + 0.372 * tensor[1])
        rotated = np.array([basis.T @ matrix @ basis for matrix in tensor])
        for row in range(len(ids)):
            for col in range(row):
                diff = rotated[:, row, row] - rotated[:, col, col]
                mingap = 0.0001 * np.max(abs(rotated))
                if abs(vals[row] - vals[col]) < max(mingap, 0.013 * np.linalg.norm(diff)):
                    which = np.argmax(abs(diff))
                    diag2, basis2 = np.linalg.eigh(rotated[which][np.ix_([col, row], [col, row])])
                    if abs(basis2[0, 0]) < 0.7071:
                        basis2 = basis2[:, ::-1]
                    basis[:, [col, row]] = basis[:, [col, row]] @ basis2
                    rotated[:, :, [col, row]] = rotated[:, :, [col, row]] @ basis2
                    rotated[:, [col, row], :] = basis2.T @ rotated[:, [col, row], :]
        rotations.append(basis.T)
    return Coordinates(groups, rotations, diagonal)


def graph_edges(problem, transform, family):
    rng = problem.rng
    origin = problem.origin
    dimension = len(origin)
    successor = np.full(dimension, -1, dtype=int)
    weight = np.zeros(dimension)
    groups = [idx for inds, _ in transform.widths for idx in inds]
    membership = np.zeros(dimension, dtype=int)
    for index, idx in enumerate(groups):
        membership[idx] = index
    for phase in (0, 1):
        coeffs, probes, masks = ([], [], [])
        completed = np.bincount(successor[successor >= 0], minlength=dimension) > 0
        if phase == 1 and family == "quartic":
            needed = (successor < 0) & ~completed
        else:
            needed = successor < 0
        for _ in range(
            problem.config.get("graph_probes", 22)
            if phase == 0
            else problem.config.get("internal_probes", 15)
        ):
            if phase == 0:
                mask = rng.integers(0, 2, size=len(groups))[membership].astype(bool)
                first = rng.uniform(-2.5, 2.5, dimension) * mask
                second = rng.uniform(-2.5, 2.5, dimension) * ~mask
            else:
                mask = rng.integers(0, 2, size=dimension).astype(bool)
                first = np.zeros_like(origin)
                second = first.copy()
                for inds, mats in transform.widths:
                    for ids, mat in zip(inds, mats):
                        if not needed[ids].any():
                            continue
                        rows = mat * transform.diagonal[ids][None, :]
                        for pos, chosen in ((first, mask[ids]), (second, ~mask[ids])):
                            constraint = np.linalg.qr(rows[~chosen].T, mode="reduced")[0]
                            raw = rng.normal(size=len(ids))
                            raw -= constraint @ (constraint.T @ raw)
                            pos[ids] = raw * (2.0 / max(np.max(abs(raw)), 1e-06))
            signal = transform.forward(first + second)
            change = transform.gradient(
                problem.grad(first + second)
                - problem.grad(first)
                - (problem.grad(second) - problem.initial_grad)
            )
            coeffs.append(change)
            probes.append(signal)
            masks.append(mask)
        cuts = np.array(masks).T.copy()
        signals = np.array(probes).T.copy()
        outputs = np.array(coeffs).T.copy()
        peaks = np.max(abs(outputs), axis=1)
        typical = np.median(peaks[peaks >= np.quantile(peaks, 0.55)])
        for idx in np.flatnonzero(needed & (peaks > max(1e-16, typical * 1e-09))):
            obs = outputs[idx]
            if phase == 0:
                expected = cuts[idx] ^ (abs(obs) > max(peaks[idx] * 1e-06, typical * 1e-11))
                reps = [ids[0] for ids in groups]
                distance = np.count_nonzero(cuts[reps] != expected, axis=1)
                candidates = np.concatenate(
                    [groups[index] for index in np.flatnonzero(distance <= min(distance) + 1)]
                )
            else:
                candidates = groups[membership[idx]]
            pred = signals[candidates] * signals[idx] * (cuts[candidates] != cuts[idx])
            pn = np.linalg.norm(pred, axis=1)
            match = pred @ obs / (pn + 1e-90)
            best = np.argmax(abs(match))
            if abs(match[best]) > 0.999 * np.linalg.norm(obs):
                successor[idx] = candidates[best]
                weight[idx] = match[best] / max(pn[best], 1e-90)
    return (successor, weight)


def solve_rosen(problem, trans, succ, cross):
    """Use the cubic coefficient and edge couplings to infer scaling and translation."""
    origin = problem.origin
    base = trans.gradient(problem.initial_grad)
    source = np.flatnonzero(succ >= 0)
    target = succ[source]
    magnitude = []
    b_estimates = []
    for _ in range(5):
        direction = problem.rng.uniform(-1.9, 1.9, len(origin))
        latent = trans.forward(direction)
        grads = np.stack(
            [trans.gradient(problem.grad(mult * direction)) for mult in (-1.0, 1.0, 2.0)]
        )
        square = 0.5 * (grads[0] + grads[1]) - base
        cubic = (grads[2] - 3 * grads[1] + 3 * base - grads[0]) / 6.0
        quart = cubic / latent**3 / 400.0
        magnitude.append(quart)
        np.add.at(square, target, -0.5 * cross[source] * latent[source] ** 2)
        square[source] -= cross[source] * latent[source] * latent[target]
        b_estimates.append(square / (1200 * quart * latent**2 + 1e-100))
    quart = np.median(magnitude, axis=0)
    end_index = np.argmin(abs(quart))
    missing = np.flatnonzero((succ < 0) & (np.arange(len(base)) != end_index))
    if len(missing) and len(missing) < 64:
        unclaimed = np.setdiff1d(np.arange(len(base)), target)
        queries = [
            problem.rng.uniform(-2.8, 2.8, len(base))
            for _ in range(max(30, min(100, 8 + 2 * len(missing))))
        ]
        inputs = np.array([trans.forward(vec) for vec in queries]).T
        outputs = np.array([trans.gradient(problem.grad(vec)) - base for vec in queries]).T
        for row in missing:
            latent = inputs[row]
            pred = source[target == row]
            possible = pred if len(pred) else missing[missing != row][:8]
            common = [latent, latent**2, latent**3] + [
                item for other in possible for item in (inputs[other], inputs[other] ** 2)
            ]
            best_error = np.inf
            for col in unclaimed:
                if row == col:
                    continue
                design = np.array(common + [inputs[col], latent * inputs[col]]).T
                coeff = np.linalg.lstsq(design, outputs[row], rcond=1e-13)[0]
                error = np.linalg.norm(design @ coeff - outputs[row])
                if error < best_error:
                    succ[row] = col
                    cross[row] = coeff[-1]
                    best_error = error
        if not np.any((succ < 0) & (np.arange(len(base)) != end_index)):
            return solve_rosen(problem, trans, succ, cross)
    b = np.median(b_estimates, axis=0)
    first = np.setdiff1d(source, target)
    last = np.setdiff1d(target, source)
    scale_unnorm = -cross[source] / (400 * np.sqrt(np.maximum(quart[source], 1e-60)))
    valid = np.isin(target, source)
    gain = np.median(
        abs(scale_unnorm[valid]) / np.maximum(abs(quart[target[valid]]), 1e-60) ** 0.25
    )
    factor = np.ones_like(base)
    factor[target] = scale_unnorm / gain**2
    factor[first] = np.maximum(abs(quart[first]), 1e-60) ** 0.25 / gain
    affine = b * factor
    for idx in last:
        pred = source[target == idx][0]
        affine[idx] = base[idx] / (200 * gain**4 * factor[idx]) + affine[pred] ** 2
    affine[first] = b[first] * factor[first]
    y = (1 - affine) / factor
    point = trans.inverse(y)
    first_value, _ = problem.value_grad(point)
    if len(first):
        y[first] -= 2 / factor[first]
        trial = trans.inverse(y)
        second_value, _ = problem.value_grad(trial)
        if second_value < first_value:
            factor[first] *= -1.0
    if len(first) <= 2:
        from .chart_polish import polish

        return polish(problem, trans, factor, source, target, "rosen", problem.best_x, gain**4)
    return problem.best_x


def calibrated_points(trans, source, offset, around):
    is_even = np.zeros(len(around), bool)
    is_even[source] = True
    packs = []
    for inds, mats in trans.widths:
        for idx, mat in zip(inds, mats):
            candidates = list(np.flatnonzero(is_even[idx]))
            rows = mat * trans.diagonal[idx][None, :]
            center = around[idx]
            goals = -offset[idx] - rows @ center
            bundles = []
            while candidates:
                take = []
                left = []
                point = None
                for row in candidates:
                    active = take + [row]
                    trial = center + np.linalg.lstsq(rows[active], goals[active], rcond=1e-12)[0]
                    if np.max(abs(trial)) < 4.9:
                        take = active
                        point = trial
                    else:
                        left.append(row)
                if not take:
                    row = left.pop(0)
                    take = [row]
                    vec = rows[row]
                    direction = vec * np.sign(goals[row])
                    low = 0.0
                    high = 1.0
                    while high < 10000000000.0 and (
                        np.clip(center + high * direction, -4.99, 4.99) - center
                    ) @ direction < abs(goals[row]):
                        high *= 2
                    for _ in range(45):
                        mid = 0.5 * (low + high)
                        if (
                            np.clip(center + mid * direction, -4.99, 4.99) - center
                        ) @ direction < abs(goals[row]):
                            low = mid
                        else:
                            high = mid
                    point = np.clip(center + high * direction, -4.99, 4.99)
                bundles.append((idx[take], point))
                candidates = left
            packs.append((idx, bundles))
    for pos in range(max((len(bundles) for _, bundles in packs))):
        point = around.copy()
        selected = []
        for idx, bundles in packs:
            if len(bundles) > pos:
                active, point[idx] = bundles[pos]
                selected.extend(active)
        yield (np.asarray(selected), point)


def solve_quartic(problem, trans, succ, cross):
    from .pairfit import solve

    return solve(problem, trans, succ, cross)
