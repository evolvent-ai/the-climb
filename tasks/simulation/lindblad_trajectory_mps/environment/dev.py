#!/usr/bin/env python3
"""Public development runner — your unbudgeted self-check.

    python3 /app/dev.py --panel 0            # one full D1-D12 panel
    python3 /app/dev.py --panel 0 --case D5 --case unital_monitoring:tfim
    python3 /app/dev.py --panel 0 --out /tmp/dev0

Runs all twelve visible cases through exactly the submission path the grader
uses, scores them against their full-density numerical references with the public metric, and
prints the diagnostics the hidden panel will never give you:

* E overall, per physical group and per case;
* the per-observable RMS residual and the full prediction/reference traces;
* the 128-path sample variance at every output point (how much of your error is
  Monte-Carlo noise rather than bias);
* the largest squared discarded singular-value weight (how much of it is
  truncation) and the maximum bond dimension actually reached;
* wall time and every work-meter counter.

The four panels differ only in their seed label (``DEV0`` .. ``DEV3``), so
running all four gives you a mean and a standard error for E. This is free and
uncounted; only ``loop-test`` spends from your feedback budget.
"""
from __future__ import annotations

import os

# Determinism and reproducible timing: one BLAS thread per worker process. These
# must be set before numpy is imported, and the panel already runs one process
# per case, so threading would only oversubscribe the fixed core budget.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import fcntl
import json
import math
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from oqmd.scoring import Invalid, score_panel  # noqa: E402
from run_panel import run_panel  # noqa: E402

VISIBLE_DIR = os.path.join(_HERE, "data")
DEV_LOCK_DIR = os.environ.get("TASK_DEV_LOCK_DIR", "/tmp/task_lindblad_dev_locks")


class PanelAlreadyRunning(RuntimeError):
    """Raised when another dev.py owns the same visible-panel lock."""


def _acquire_panel_lock(panel: int, *, lock_dir=DEV_LOCK_DIR):
    """Return a held advisory lock for *panel*, or fail without waiting."""
    os.makedirs(lock_dir, mode=0o700, exist_ok=True)
    path = os.path.join(os.fspath(lock_dir), f"DEV{panel}.lock")
    flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise PanelAlreadyRunning(f"visible panel DEV{panel} is already running") from exc
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode("ascii"))
    return os.fdopen(fd, "r+")


def _rms_per_observable(pred_case, ref_case):
    names = ref_case["observables"]
    n_obs = len(names)
    acc = [0.0] * n_obs
    rows = len(ref_case["values"]) - 1
    for k in range(1, len(ref_case["values"])):
        for o in range(n_obs):
            acc[o] += (float(pred_case["values"][k][o])
                       - float(ref_case["values"][k][o])) ** 2
    return {names[o]: math.sqrt(acc[o] / rows) for o in range(n_obs)}


def _select_cases(cases, references, selectors):
    """Select visible case IDs or ``group:model`` keys in panel order."""
    if not selectors:
        return cases, references

    selected_ids = set()
    for selector in selectors:
        matches = [
            case["id"]
            for case in cases
            if case["id"] == selector
            or f"{case['group']}:{case['model']}" == selector
        ]
        if not matches:
            raise ValueError(f"no visible case matches selector {selector!r}")
        selected_ids.update(matches)

    ref_by_id = {ref["id"]: ref for ref in references}
    selected_cases = [case for case in cases if case["id"] in selected_ids]
    try:
        selected_refs = [ref_by_id[case["id"]] for case in selected_cases]
    except KeyError as exc:
        raise ValueError(f"visible reference missing for case {exc.args[0]!r}") from exc
    return selected_cases, selected_refs


def _run(args: argparse.Namespace) -> int:
    """Run one visible panel while the caller retains its single-flight lock."""
    with open(os.path.join(VISIBLE_DIR, "panel.json")) as fh:
        cases = json.load(fh)["cases"]
    with open(os.path.join(VISIBLE_DIR, "reference.json")) as fh:
        references = json.load(fh)["cases"]
    try:
        cases, references = _select_cases(cases, references, args.case)
    except ValueError as exc:
        print(f"INVALID: {exc}")
        return 1

    label = f"DEV{args.panel}"
    case_ids = ",".join(case["id"] for case in cases)
    print(f"STARTED visible panel {label} ({case_ids}); this blocking batch may remain quiet "
          "until the complete result is ready.", flush=True)
    result = run_panel(cases, label=label, policy_python=args.policy_python,
                       source_root=_HERE,
                       interface_path=os.path.join(_HERE, "interface.py"),
                       config_path=args.config, workers=args.workers,
                       wall_sec=args.wall_sec)
    if result["status"] != "ok":
        print(f"INVALID: {result['status']}: {result.get('error','')[:400]}")
        return 1

    try:
        scored = score_panel(result["cases"], references)
    except Invalid as exc:
        print(f"INVALID ({exc.category}): {exc.detail}")
        return 1

    ref_by = {c["id"]: c for c in references}
    print(f"panel {label}: E = {scored['E']:.6f}   "
          f"({scored['n_points']} scored points, {result['wall_sec']:.1f} s)")
    print("  group NRMSE:")
    for group, value in sorted(scored["groups"].items()):
        print(f"    {group:24s} {value:.6f}")
    print("  per case:")
    for case in result["cases"]:
        meter = case["meter"]
        var = case.get("path_variance") or [0.0]
        print(f"    {case['id']:4s} sqrt(mean_z)={math.sqrt(scored['cases'][case['id']]):.6f} "
              f"wall={case['wall_sec']:6.1f}s maxbond={int(meter['max_bond'])} "
              f"max_discarded_sq={meter['max_discarded_sq']:.2e} "
              f"jumps={int(meter['jumps'])} mean_path_var={sum(var)/len(var):.4f}")
    print("  worst observables (RMS residual):")
    for case in result["cases"]:
        rms = _rms_per_observable(case, ref_by[case["id"]])
        worst = sorted(rms.items(), key=lambda kv: -kv[1])[:4]
        print(f"    {case['id']:4s} " + "  ".join(f"{k}={v:.4f}" for k, v in worst))

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, f"{label}.json"), "w") as fh:
            json.dump({"label": label, "score": scored, "result": result,
                       "reference": references}, fh, indent=1)
        print(f"  full traces -> {os.path.join(args.out, label + '.json')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=int, default=0, choices=(0, 1, 2, 3))
    ap.add_argument(
        "--case", action="append", default=[], metavar="ID_OR_GROUP:MODEL",
        help="repeatable visible case ID or group:model selector",
    )
    ap.add_argument("--out", default=None, help="directory for the full traces")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--wall-sec", type=float, default=1080.0)
    ap.add_argument("--policy-python", default=sys.executable)
    ap.add_argument("--config", default=os.path.join(_HERE, "config.yaml"))
    args = ap.parse_args()

    try:
        panel_lock = _acquire_panel_lock(args.panel)
    except PanelAlreadyRunning as exc:
        print(f"BUSY: {exc}; wait for the original process instead of launching "
              "a duplicate.", flush=True)
        return 2

    try:
        return _run(args)
    finally:
        panel_lock.close()


if __name__ == "__main__":
    sys.exit(main())
