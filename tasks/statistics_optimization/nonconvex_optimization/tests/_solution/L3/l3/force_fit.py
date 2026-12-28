"""Infer missing warp rows by diagonalizing projected gradient differences."""

from __future__ import annotations

import numpy as np


class ForceRecovery:
    def __init__(self, problem, field):
        self.field = field
        self.problem = problem
        self.groups = field.groups
        self.rows = [[] for idx in self.groups]
        self.rhs = [[] for idx in self.groups]
        self.alphas = [[] for idx in self.groups]
        self.errors = [[] for idx in self.groups]
        self.xdata = []
        self.ydata = []
        if hasattr(field, "rows"):
            self.rows = [list(rows) for rows in field.rows]
            self.rhs = [list(rhs) for rhs in field.rhs]
            self.errors = [[0.0] * len(rows) for rows in self.rows]
            self.alphas = [[0.0] * len(rows) for rows in self.rows]
        self.preknown = list(map(len, self.rows))
        self.visited = [set() for idx in self.groups]
        self.hdata = [[] for idx in self.groups]

    def record(self, point):
        y = self.field.query(point)
        self.xdata.append(point)
        self.ydata.append(y)
        return y

    def unknown(self):
        return [
            np.linalg.qr(np.array(rows).reshape(-1, len(idx)).T, mode="complete")[0][
                :, len(rows) :
            ].T.copy()
            for rows, idx in zip(self.rows, self.groups)
        ]

    def explore(self, frames, count):
        rng = self.problem.rng
        for _ in range(count):
            point = self.field.center.copy()
            for idx, frame in zip(self.groups, frames):
                if not len(frame):
                    continue
                from .spectral_field import scattering

                point[idx] += scattering(
                    frame, self.field.radius[idx] * 0.997, rng, rng.uniform(0.62, 1.45)
                )
                continue
            self.record(point)

    def add_candidates(self, possible, max_error):
        xdata = np.asarray(self.xdata)
        ydata = np.asarray(self.ydata)
        batch = []
        positions = []
        candidates = []
        responses = []
        for pos, (mat, idx) in enumerate(zip(possible, self.groups)):
            if len(mat):
                batch.extend(mat)
                positions.extend([pos] * len(mat))
                candidates.extend(mat @ xdata[:, idx].T)
                responses.extend(mat @ ydata[:, idx].T)
        if not batch:
            return
        for start in range(0, len(batch), 400):
            from .ridge import log_curves as choose

            ori, offset, alpha, gain, loss = choose(
                np.array(candidates[start : start + 400]), np.array(responses[start : start + 400])
            )
            for relative in np.argsort(loss):
                if loss[relative] > max_error:
                    break
                entry = start + relative
                pos = positions[entry]
                row = ori[relative] * batch[entry]
                if self.rows[pos] and np.max(abs(np.asarray(self.rows[pos]) @ row)) > 0.15:
                    continue
                if np.ptp(candidates[entry]) < 1e-12 or np.ptp(responses[entry]) < 1e-12 * max(
                    1e-70, abs(gain[relative])
                ):
                    continue
                self.rows[pos].append(row)
                self.rhs[pos].append(offset[relative])
                self.alphas[pos].append(alpha[relative])
                self.errors[pos].append(loss[relative])

    def hessian_round(self, frames, proportion=0.78, max_error=0.03):
        proportion = self.problem.config.get("sketch_prop", proportion)
        xdata = np.asarray(self.xdata)
        ydata = np.asarray(self.ydata)
        center = self.field.center.copy()
        base = np.zeros_like(center)
        rng = self.problem.rng
        tests = []
        kmax = 0
        for pos, (idx, frame) in enumerate(zip(self.groups, frames)):
            size = len(frame)
            if not size:
                tests.append(np.zeros((0, 0)))
                continue
            bank = ydata[:, idx] @ frame.T
            residual = bank - np.median(bank, axis=0)
            _, sv, right = np.linalg.svd(residual, full_matrices=False)
            score = np.linalg.norm(residual @ right.T / (sv + sv[0] * 5e-05 + 1e-50) ** 0.7, axis=1)
            if self.visited[pos]:
                score[list(self.visited[pos])] = -1.0
            index = np.argmax(score)
            self.visited[pos].add(index)
            center[idx] = xdata[index, idx]
            base[idx] = ydata[index, idx]
            cols = min(size, max(3, int(np.ceil(size * proportion)) + 1))
            tests.append(np.linalg.qr(rng.normal(size=(size, cols)), mode="reduced")[0])
            kmax = max(kmax, cols)
        base = self.record(center)
        outputs = [np.zeros_like(test) for test in tests]
        full = [np.zeros((len(idx), test.shape[1])) for idx, test in zip(self.groups, tests)]
        radius = self.problem.config.get("field_eps", 1.5e-05)
        for col in range(kmax):
            direction = np.zeros_like(center)
            for idx, frame, test in zip(self.groups, frames, tests):
                if test.shape[1] > col:
                    direction[idx] = test[:, col] @ frame
            grad = (self.field.query(center + radius * direction) - base) / radius
            for idx, frame, out, block in zip(self.groups, frames, outputs, full):
                if out.shape[1] > col:
                    out[:, col] = frame @ grad[idx]
                    block[:, col] = grad[idx]
        possible = []
        for pos, (frame, out, test, block) in enumerate(zip(frames, outputs, tests, full)):
            if not len(frame):
                possible.append([])
                continue
            self.hdata[pos].append((frame.T @ test, block))
            if out.shape[0] == out.shape[1]:
                hess = out @ test.T
                vals, basis = np.linalg.eigh(0.5 * (hess + hess.T))
                select = abs(vals) > max(np.max(abs(vals)) * 1e-08, 1e-70)
                possible.append(basis[:, select].T @ frame)
            else:
                left, sing, _ = np.linalg.svd(out, full_matrices=False)
                rank = max(1, np.sum(sing > max(sing[0] * 2e-07, 1e-60)))
                left = left[:, :rank]
                hess = left.T @ out @ np.linalg.pinv(left.T @ test, rcond=1e-07)
                vals, basis = np.linalg.eigh(0.5 * (hess + hess.T))
                possible.append(basis.T @ left.T @ frame)
        self.add_candidates(possible, max_error)

    def retrospective(self, max_error=0.03):
        frames = self.unknown()
        possible = []
        for pos, frame in enumerate(frames):
            size = len(frame)
            if size == 0:
                possible.append([])
                continue
            matrices = []
            for direct, output in self.hdata[pos]:
                inp = frame @ direct
                obs = frame @ output
                if np.linalg.norm(inp) < 0.15:
                    continue
                left, sv, right = np.linalg.svd(inp, full_matrices=False)
                rank = np.sum(sv > 0.037 * sv[0])
                left = left[:, :rank]
                right = right[:rank]
                obs = obs @ right.T / sv[:rank]
                if rank == size:
                    hess = obs @ left.T
                else:
                    basis, vals, _ = np.linalg.svd(obs, full_matrices=False)
                    obsrank = max(1, np.sum(vals > vals[0] * 0.0001))
                    if obsrank >= rank - 1:
                        continue
                    basis = basis[:, :obsrank]
                    hess = (
                        basis
                        @ (basis.T @ obs @ np.linalg.pinv(basis.T @ left, rcond=1e-05))
                        @ basis.T
                    )
                hess = 0.5 * (hess + hess.T)
                if np.linalg.norm(hess) > 1e-75:
                    matrices.append(hess)
            if matrices:
                norms = np.array([np.linalg.norm(hess) for hess in matrices])
                mats = np.array(matrices) / np.maximum(norms, norms.max() * 0.0003)[:, None, None]
                vals, basis = np.linalg.eigh(
                    np.tensordot(np.linspace(1.0, 1.45, len(mats)), mats, axes=1)
                )
                possible.append(basis[:, abs(vals) > 1e-08].T @ frame)
            else:
                possible.append([])
        self.add_candidates(possible, max_error)
