#!/usr/bin/env python3
"""loop_test backend - coarse mid-run feedback. NO RETRAIN.

Scores the checkpoint the agent currently has on a fixed hidden-test SUBSET, via
the same design -> fold -> score path the final verifier uses (step_2.run_design
+ step_3.score). The final verifier is the authoritative one and retrains from
clean source; this channel exists so a 2h training run can be steered.

Prints exactly one line on success:
    {"scores": {"nsr": <0-1>, "sctm": <0-1>}}
On failure, prints {"ok": false, "error": <fixed coarse category>} and exits 0.
The current shared daemon accepts only score objects, so it maps these backend
failures to oracle_no_output. The client then exits nonzero. Backend categories
are kept for maintainer diagnostics; they are not agent-visible feedback.

The GRADED score is the mean of TWO pools' composites; this channel sees a
subset of the primary pool only. That caveat lives in instruction.md's loop_test
section, in prose: the co-resident daemon forwards only finite NUMERIC score
values (infra/coresident/loop_test_server.py, _sanitize_scores), so a string label
in this map would be dropped silently, never shown to the agent. The second
pool is verifier-only by declaration (see task.toml's pdb_datesplit_hidden_test
mount) so that a 10-call feedback budget cannot be spent overfitting it.

Never prints per-chain scores, chain ids, native sequences, split membership or
seeds. The subset composite is (nsr + sctm) / 2 and is not returned separately.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)


def _sanitize_env() -> None:
    """Drop inherited knobs so an agent-set variable cannot widen the boundary."""
    for var in ("TASK_HIDDEN_DIR", "TASK_HIDDEN_DIR_OOD", "TASK_SUBSET_SIZE",
                "HANDOUT_DIR", "TASK_INTERNAL_HANDOUT_DIR", "FIXED_FILES_JSON"):
        os.environ.pop(var, None)


_sanitize_env()

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner          # noqa: E402
from pipeline import step_3_scorer as scorer          # noqa: E402

def _failure(code: str) -> int:
    print(json.dumps({"ok": False, "error": code}))
    return 0


def main() -> int:
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    app_dir = "/app"
    try:
        with open(os.path.join(tests_dir, "ladder", "spec.json")) as f:
            cfg = json.load(f)
    except Exception:  # noqa: BLE001
        cfg = {}
    num_seqs = int(cfg.get("num_seqs", 8))
    k_test = int(cfg.get("loop_test_subset_size", 600))
    design_wall = float((cfg.get("budgets") or {}).get("loop_test_design_wall_sec", 2400))

    # Tamper gate only: loop_test does not retrain, so no source copy is needed.
    try:
        submission.restore_fixed_files(app_dir, tests_dir)
    except Exception as exc:  # noqa: BLE001 - coarse channel: never leak detail
        print(f"[loop_test] staging_error: {type(exc).__name__}", file=sys.stderr)
        return _failure("staging_error")

    ckpt_dir = os.environ.get("TASK_CKPT_DIR", "/app/runs/latest")
    if not os.path.isdir(ckpt_dir) or not any(
            n.endswith((".pt", ".bin", ".safetensors")) for n in os.listdir(ckpt_dir)):
        return _failure("checkpoint_missing")

    work = tempfile.mkdtemp(prefix="task_pif_loop_test_")
    private_work = None
    try:
        private_work = tempfile.mkdtemp(prefix="task_pif_loop_test_private_")
        # Stratified, NOT the alphabetical head - see stratified_subset's docstring:
        # the head is length-biased short and that bias is tie_tolerance-sized.
        all_ids = scorer.hidden_manifest(tests_dir)
        chain_ids = scorer.stratified_subset(
            all_ids, scorer.hidden_lengths(), k_test,
            seed=int(cfg.get("loop_test_subset_seed", 0)),
            classes=scorer.hidden_classes() or None)
        bundle, natives, native_pdb_dir = scorer.build_bundle(
            tests_dir, chain_ids, work, private_dir=private_work)
        dr = runner.run_design(app_dir, ckpt_dir, bundle,
                               os.path.join(work, "designs.json"),
                               num_seqs=num_seqs, seed=1, wall_sec=design_wall)
        if not dr["ok"]:
            if dr["reason"].startswith("design_wall"):
                code = "sampling_timeout"
            elif dr["reason"].startswith("design_failed"):
                code = "sampling_failed"
            else:
                code = "malformed_output"
            return _failure(code)
        # Validate before folding so invalid sequences are not mislabeled as
        # a scorer failure. Exception text may identify hidden chains: omit it.
        scoring = scorer.load_scoring(tests_dir)
        try:
            scoring.validate_designs(
                dr["designs"], {cid: len(seq) for cid, seq in natives.items()}, num_seqs)
        except scoring.ScoringError:
            return _failure("malformed_output")
        pool = scorer.score(tests_dir, dr["designs"], natives, native_pdb_dir,
                            num_seqs=num_seqs, scratch=os.path.join(private_work, "folds"))
        if not all(math.isfinite(float(value)) for value in (pool.nsr, pool.sctm)):
            return _failure("scoring_error")
        # Two numbers only: the daemon drops anything non-numeric, so the
        # "primary pool subset" caveat is stated to the agent in instruction.md.
        print(json.dumps({"scores": {"nsr": round(pool.nsr, 4),
                                     "sctm": round(pool.sctm, 4)}}))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[loop_test] {type(exc).__name__}", file=sys.stderr)
        return _failure("scoring_error")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if private_work:
            scorer.remove_scoring_scratch(private_work)


if __name__ == "__main__":
    sys.exit(main())
