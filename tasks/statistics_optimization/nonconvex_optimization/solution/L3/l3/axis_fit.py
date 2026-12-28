"""Fit warp axes in the orthogonal complement of previously accepted rows."""

from __future__ import annotations

import numpy as np

from .harmonics import fitting, phase_axes
from .spectral_field import nullspace


def filter_basis(count, degree=2):
    times = np.linspace(-1.0, 1.0, count)
    return np.linalg.qr(np.polynomial.polynomial.polyvander(times, degree), mode="complete")[0][
        :, degree + 1 :
    ].T


def solve_axes(x, data, frame, rng, cfg):
    from .levy_model import merge

    x = x @ frame.T
    raw = data @ frame.T
    if not len(frame):
        return []
    flat = raw.transpose(1, 0, 2).reshape(raw.shape[1], -1)
    norm = np.maximum(1e-80, np.linalg.norm(flat, axis=1))
    u, s, _ = np.linalg.svd(flat / norm[:, None], full_matrices=False)
    use = s > max(s[0] * cfg.get("load_noise", 1e-07), 1e-70)
    fields = np.einsum("kv,tvd->tkd", u[:, use].T / norm[None, :] / s[use, None], raw)
    num = fields.shape[1]
    bank = []
    dim = len(frame)
    if not num:
        return []
    for round_no in range(cfg.get("load_reps", 4)):
        trusted = [v[0] for v in bank if v[3] < cfg.get("load_trust", 3.5e-05)]
        free = nullspace(trusted, dim)
        if not len(free):
            break
        z = fields @ free.T
        points = x @ free.T
        if num == 1:
            im = np.zeros_like(z[:, 0])
            re = z[:, 0]
        elif round_no == 0:
            re = z[:, 0]
            im = z[:, 1]
        else:
            mix = np.linalg.qr(rng.normal(size=(num, 2)), mode="reduced")[0]
            zi = np.einsum("tkd,kj->tjd", z, mix)
            re = zi[:, 0]
            im = zi[:, 1]
        im = im * np.linalg.norm(re) / max(1e-85, np.linalg.norm(im))
        y = re + 1j * im
        axes = phase_axes(y)
        if num >= 3 and (round_no == 0 or len(points) < len(free) + 3):
            from .pencils import candidates

            extra = candidates(z, rng, cfg)
            if extra:
                allrows = np.vstack([axes] + extra)
                vals = allrows @ z.transpose(0, 2, 1)
                cc = vals.transpose(1, 0, 2)
                mag = np.maximum(1e-82, np.sum(cc**2, axis=(1, 2)))
                gram = cc.transpose(0, 2, 1) @ cc
                score = np.maximum(0.0, 1.0 - np.linalg.eigvalsh(gram)[:, -1] / mag)
                retain = []
                for j in np.argsort(score):
                    row = allrows[j]
                    if not retain or np.max(abs(np.stack(retain) @ row)) < 0.94:
                        retain.append(row)
                    if len(retain) >= len(free) + max(4, len(free) // 3):
                        break
                axes = np.array(retain)
        rows, cuts, alphas, err = fitting(axes, points, y, cfg.get("load_fit", 9))
        entries = [(r @ free, b, a, e) for r, b, a, e in zip(rows, cuts, alphas, err)]
        bank = merge(bank, entries)
    return [(r @ frame, b, a, e) for r, b, a, e in bank]
