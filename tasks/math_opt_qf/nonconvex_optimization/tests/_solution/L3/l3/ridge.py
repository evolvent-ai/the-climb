"""Fit the location and strength of asymmetric one-dimensional gradient responses."""

from __future__ import annotations

import numpy as np


def terms(t):
    arg = np.maximum(t, 1e-40)
    root = np.sqrt(arg)
    log = np.log(arg)
    return (root * log, root * (1.0 + 0.5 * log))


def log_curves(coords, values):
    count, length = coords.shape
    gain = np.median(values, axis=1)
    sgn = np.where(gain >= 0, 1.0, -1.0)
    mag = np.maximum(1e-70, np.median(abs(values), axis=1))
    normalized = values * (sgn / mag)[:, None]
    negative = np.mean(normalized < 0.02, axis=1)
    target = np.log(np.maximum(normalized, 0.02))
    average = np.mean(target, axis=1)
    fluct = target - average[:, None]
    var = np.sum(fluct**2, axis=1)
    tops = np.full((count, 2), np.inf)
    pars = np.zeros((count, 2, 4))
    seq = np.arange(count)
    for ind, sign in enumerate((1.0, -1.0)):
        for offset in np.arange(-8.75, 8.9, 0.42):
            first, second = terms(sign * coords - offset)
            h = first + second
            h -= np.mean(h, axis=1)[:, None]
            alpha = np.clip(
                np.sum(fluct * h, axis=1) / np.maximum(np.sum(h * h, axis=1), 1e-60), 3e-05, 0.51
            )
            for _ in range(1):
                coeff = alpha[:, None]
                slope = 1.0 + coeff * second
                shape = coeff * first + np.log(slope)
                residual = shape - target
                residual -= np.mean(residual, axis=1)[:, None]
                deriv = first + second / slope
                deriv -= np.mean(deriv, axis=1)[:, None]
                alpha = np.clip(
                    alpha
                    - np.sum(residual * deriv, axis=1)
                    / np.maximum(1e-60, np.sum(deriv**2, axis=1)),
                    1e-06,
                    0.51,
                )
            shape = alpha[:, None] * first + np.log1p(alpha[:, None] * second)
            inter = average - np.mean(shape, axis=1)
            loss = np.sum((shape + inter[:, None] - target) ** 2, axis=1)
            upd = loss < tops[:, ind]
            tops[upd, ind] = loss[upd]
            pars[upd, ind, 0] = offset
            pars[upd, ind, 1] = alpha[upd]
            pars[upd, ind, 2] = inter[upd]
            pars[upd, ind, 3] = sign
    par = pars[seq, tops.argmin(axis=1)]
    sign = par[:, 3].copy()
    par = par[:, :3].copy()
    data = sign[:, None] * coords

    def residual(par, jac=False):
        arg = data - par[:, 0, None]
        coeff = par[:, 1, None]
        first, second = terms(arg)
        slope = 1.0 + coeff * second
        res = par[:, 2, None] + coeff * first + np.log(slope) - target
        if not jac:
            return np.sum(res * res, axis=1)
        t = np.maximum(arg, 1e-16)
        log = np.log(t)
        deriv = np.where(
            arg > 0.0, coeff / np.sqrt(t) * (1.0 + 0.5 * log + (1.0 + 0.25 * log) / slope), 0.0
        )
        return (res, np.stack((-deriv, first + second / slope, np.ones_like(arg)), axis=-1))

    damp = np.full(count, 1e-06)
    for _ in range(20):
        res, jac = residual(par, True)
        gram = jac.transpose(0, 2, 1) @ jac
        diag = np.arange(3)
        gram[:, diag, diag] += damp[:, None] * np.maximum(1e-08, gram[:, diag, diag]) + 1e-15
        move = np.linalg.solve(gram, -jac.transpose(0, 2, 1) @ res[:, :, None])[:, :, 0]
        trial = par + move / np.maximum(1.0, abs(move[:, 0, None]) / 0.75)
        trial[:, 0] = np.clip(trial[:, 0], -12.0, 12.0)
        trial[:, 1] = np.clip(trial[:, 1], 1e-08, 0.52)
        better = residual(trial) < np.sum(res**2, axis=1)
        par = np.where(better[:, None], trial, par)
        damp = np.where(
            better, np.maximum(1e-10, damp * 0.22), np.minimum(1000000000.0, damp * 7.0)
        )
    loss = np.sqrt(residual(par) / np.maximum(1e-30, var)) + 1.5 * negative
    return (sign, par[:, 0], par[:, 1], np.exp(np.clip(par[:, 2], -40.0, 40.0)) * mag * sgn, loss)


def fit_ridges(mat, off, strength, gains, points, observed, iterations=12):
    size = points.shape[1]
    count = len(mat)
    if not count:
        return (mat, off, strength, gains, np.array([]))
    basis = mat.copy()
    offset = off.copy()
    alpha = strength.copy()
    sc = np.maximum(abs(gains), 1e-65)
    gain = gains / sc
    damp = np.full(count, 0.0002)

    def evaluate(rows, ofs, coeff, scale, jac=False):
        arg = rows @ points.T - ofs[:, None]
        first, second = terms(arg)
        act = coeff[:, None]
        sl = 1.0 + act * second
        ex = np.exp(act * first)
        shape = ex * sl
        target = rows @ observed.T / sc[:, None]
        res = target - scale[:, None] * shape
        weight = 1.0 / np.maximum(0.4, np.sqrt(shape))
        if not jac:
            return np.mean((res * weight) ** 2, axis=1)
        t = np.maximum(arg, 1e-12)
        log = np.log(t)
        der = (
            np.where(
                arg > 0, act * ex / np.sqrt(t) * ((1.0 + 0.5 * log) * sl + 1.0 + 0.25 * log), 0.0
            )
            * scale[:, None]
        )
        raw = observed[None, :, :] / sc[:, None, None] - der[:, :, None] * points
        raw -= raw @ rows[:, :, None] * rows[:, None, :]
        des = np.concatenate(
            [
                raw,
                der[:, :, None],
                (-scale[:, None] * ex * (sl * first + second))[:, :, None],
                -shape[:, :, None],
            ],
            axis=2,
        )
        return (res * weight, des * weight[:, :, None])

    for _ in range(iterations):
        res, jac = evaluate(basis, offset, alpha, gain, True)
        jt = jac.transpose(0, 2, 1)
        gram = jt @ jac
        diag = np.arange(size + 3)
        sizes = np.maximum(1e-07, gram[:, diag, diag])
        gram[:, diag, diag] += (damp[:, None] + 1e-11) * sizes + 1e-12
        diff = np.linalg.solve(gram, -jt @ res[:, :, None])[:, :, 0]
        diff /= np.maximum(
            1.0,
            abs(diff[:, size, None]) / 0.4 + np.linalg.norm(diff[:, :size], axis=1)[:, None] / 0.16,
        )
        row = basis + diff[:, :size] - np.sum(diff[:, :size] * basis, axis=1)[:, None] * basis
        row /= np.maximum(1e-60, np.linalg.norm(row, axis=1)[:, None])
        val = np.clip(offset + diff[:, size], -12.0, 12.0)
        coef = np.clip(alpha + diff[:, size + 1], 1e-08, 0.52)
        amp = gain + diff[:, size + 2]
        better = evaluate(row, val, coef, amp) < np.mean(res**2, axis=1)
        basis = np.where(better[:, None], row, basis)
        offset = np.where(better, val, offset)
        alpha = np.where(better, coef, alpha)
        gain = np.where(better, amp, gain)
        damp = np.where(better, np.maximum(1e-08, damp * 0.32), np.minimum(10000000.0, damp * 5.0))
    target = basis @ observed.T / sc[:, None]
    loss = np.sqrt(evaluate(basis, offset, alpha, gain)) / np.maximum(1e-20, np.std(target, axis=1))
    return (basis, offset, alpha, gain * sc, loss)
