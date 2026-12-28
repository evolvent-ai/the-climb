#!/usr/bin/env python3
"""Test-only fixture preserving the retired policy host's RPC semantics.

This executable is parity evidence, not fixed task code.  It must never be
copied into the candidate app or imported by the runtime.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback


def _load(candidate_dir: str):
    parent = os.path.dirname(os.path.abspath(candidate_dir))
    if parent not in sys.path:
        sys.path.insert(0, parent)
    import candidate.policy as policy
    import candidate.unravelling_policy as unravelling
    import candidate.estimator_policy as estimator
    return policy, unravelling, estimator


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate-dir")
    ap.add_argument("--config")
    args = ap.parse_args()
    candidate_dir = args.candidate_dir
    if candidate_dir is None and args.config is not None:
        candidate_dir = os.path.join(
            os.path.dirname(os.path.abspath(args.config)), "candidate"
        )
    if candidate_dir is None:
        ap.error("one of --candidate-dir or --config is required")
    try:
        policy, unravelling, estimator = _load(candidate_dir)
    except Exception:
        sys.stderr.write(traceback.format_exc())
        sys.stdout.write(json.dumps({
            "ok": False, "error": "candidate modules failed to import"}) + "\n")
        sys.stdout.flush()
        return 1

    handlers = {
        "caps": lambda arg: {
            "want_schmidt": bool(getattr(policy, "WANT_SWEEP_SCHMIDT", False))},
        "macro_plans": lambda arg: [policy.plan_macro(c) for c in arg],
        "updater": lambda arg: policy.choose_updater(arg),
        "unravelling": lambda arg: [unravelling.choose_unravelling(r) for r in arg],
        "estimator": lambda arg: estimator.choose_estimator(arg),
    }

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            handler = handlers[msg["op"]]
            value = handler(msg.get("arg"))
            out = {"ok": True, "value": value}
        except Exception as exc:
            sys.stderr.write(traceback.format_exc())
            out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(out, separators=(",", ":"),
                                    allow_nan=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
