"""EDITABLE local self-check: the grader's scoring path, run by you, on your own
checkpoint, at whatever sample size you like. Unmetered - it does not count
against the loop_test budget.

    python score_local.py --ckpt /app/runs/latest --n-blocks 32768 --device 0

It (1) runs the fixed interface's sample phase into a temporary .npz, (2) runs
the fixed interface's log-prob phase on a shuffled mix of candidate and uniform
probe events to check self-consistency and uniform bridge agreement, (3) evaluates
the reference weights g(y, h) with the matrix element and forms w = g/(256 q),
and (4) prints eps_0.001, eps_0.01, ESS, integral pull, self-consistency, and
legacy calibration diagnostics using the same fixed helpers (lib/ps/metric.py,
lib/ps/checks.py).

Differences from the real grader: this runs on the checkpoint you point it at
(the final verifier retrains from clean source first), and the grader also runs
hidden differential cross-section / g-quantile bins, dual-seed uniqueness, and
VEGAS-mixture bridge sampling with hidden seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

APP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP)

from lib.ps import checks, metric  # noqa: E402
from lib.ps.pepper_bridge import BLOCK, DIM, N_HEL, MatrixElement, SIGMA_REF, SIGMA_REF_ERR  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/app/runs/latest")
    ap.add_argument("--n-blocks", type=int, default=32768)
    ap.add_argument("--n-probes", type=int, default=512, help="candidate + uniform probe events each for log_prob check")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", type=int, default=0, help="GPU for the matrix element")
    ap.add_argument("--config", default=os.path.join(APP, "config.yaml"))
    ap.add_argument("--keep", help="also copy the proposal .npz here")
    a = ap.parse_args()

    import torch
    work = tempfile.mkdtemp(prefix="task_cnf_local_")
    try:
        out = os.path.join(work, "proposal.npz")
        t0 = time.perf_counter()
        cmd = [sys.executable, os.path.join(APP, "interface.py"), "sample", "--config", a.config,
               "--ckpt", a.ckpt, "--out", out, "--n-blocks", str(a.n_blocks), "--seed", str(a.seed)]
        subprocess.run(cmd, check=True)
        t_sample = time.perf_counter() - t0
        with np.load(out) as d:
            y = np.ascontiguousarray(d["y"], dtype=np.float64)
            h = np.ascontiguousarray(d["h"], dtype=np.int64)
            lq = np.ascontiguousarray(d["log_q"], dtype=np.float64)
        checks.validate_proposal(y, h, lq, a.n_blocks)
        if a.keep:
            shutil.copyfile(out, a.keep)

        # Local per-event shuffled log_prob self-consistency check.
        rng = np.random.default_rng(int(a.seed) + 1009)
        m_cand = min(int(a.n_probes), int(a.n_blocks))
        m_ref = int(a.n_probes)
        chosen = rng.choice(a.n_blocks, size=m_cand, replace=False)
        offs = rng.integers(0, BLOCK, size=m_cand)
        idx = chosen * BLOCK + offs
        y_cand, h_cand, lq_sub = y[idx], h[chosen], lq[idx]
        y_ref = rng.random((m_ref, DIM), dtype=np.float64)
        h_ref = rng.integers(0, N_HEL, size=m_ref, dtype=np.int64)
        yq = np.concatenate([y_cand, y_ref], axis=0)
        hq = np.concatenate([h_cand, h_ref], axis=0)
        perm = rng.permutation(m_cand + m_ref)
        inv = np.empty_like(perm)
        inv[perm] = np.arange(perm.size)
        q_path = os.path.join(work, "queries.npz")
        lp_path = os.path.join(work, "log_prob.npz")
        np.savez(q_path, y=yq[perm], h=hq[perm])
        t_lp0 = time.perf_counter()
        subprocess.run(
            [sys.executable, os.path.join(APP, "interface.py"), "log-prob", "--config", a.config,
             "--ckpt", a.ckpt, "--queries", q_path, "--out", lp_path, "--seed", str(a.seed + 2017)],
            check=True,
        )
        t_lp = time.perf_counter() - t_lp0
        with np.load(lp_path) as ld:
            lq_q = np.ascontiguousarray(ld["log_q"], dtype=np.float64)
        checks.validate_log_prob_output(lq_q, m_cand + m_ref)
        lq_rec = lq_q[inv[:m_cand]]
        sc = checks.self_consistency_check(lq_sub, lq_rec)

        me = MatrixElement(device_id=a.device)
        dev = me.device
        t1 = time.perf_counter()
        try:
            w = me.weights(torch.from_numpy(y).to(dev), torch.from_numpy(h).to(dev),
                           torch.from_numpy(lq).to(dev)).cpu().numpy()
        finally:
            me.close()
        t_me = time.perf_counter() - t1

        s = metric.summarize(w)
        integ = checks.integral_check(w, SIGMA_REF, SIGMA_REF_ERR)
        cal = checks.calibration_report(y, h, lq, seed=a.seed)
        ok, why = checks.calibration_verdict(cal)
        report = {
            "eps_0001": s["eps_0001"], "eps_001": s["eps_001"], "ess_frac": s["ess_frac"],
            "nonzero_frac": s["nonzero_frac"], "n_events": s["n_trials"],
            "all_weights_finite": bool(np.isfinite(w).all()),
            "integral": integ["integral"], "integral_stderr": integ["stderr"],
            "integral_pull_z": integ["z"], "integral_ok": integ["ok"],
            "self_cons_ok": sc["ok"], "self_cons_median": sc["median"],
            "self_cons_p99": sc["p99"], "self_cons_max": sc["max"],
            "self_cons_tail_frac": sc["tail_frac"],
            "calibration_full_volume_ratio": cal["full_volume_ratio"],
            "calibration_frac_pull_gt3": cal["frac_pull_gt3"], "calibration_ok": ok,
            "sample_wall_sec": round(t_sample, 1),
            "log_prob_wall_sec": round(t_lp, 1),
            "matrix_element_sec": round(t_me, 1),
        }
        print(json.dumps(report, indent=1))
        eps_pct = 100 * s["eps_0001"] if math.isfinite(s["eps_0001"]) else float("nan")
        print(f"\neps_0.001 = {eps_pct:.4f}%   (eps_0.01 {100 * s['eps_001']:.3f}%, "
              f"ESS {100 * s['ess_frac']:.2f}%)   integral {integ['integral']:.3f} +- {integ['stderr']:.3f} "
              f"vs {SIGMA_REF} (z={integ['z']:.2f}, {'ok' if integ['ok'] else 'FAIL'})   "
              f"self_cons={'ok' if sc['ok'] else 'FAIL'} (med={sc['median']:.2e}, p99={sc['p99']:.2e})   "
              f"calibration: {why}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
