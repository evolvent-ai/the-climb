#!/usr/bin/env python3
"""Final verifier for mlp (train_eval, GPU, precomputed ladder).

Authoritative Design-B path — rebuild, then grade (re-run, don't trust):
  step_1  hash-gate the frozen backbone ([files].fixed) against
          tests/_handout/ — any edit is the `backbone_hash` rejection — and
          build a source-only copy of /app with the pristine originals
          restored; the agent's climb/mlp.py is the only file that carries.
  step_2  probe the declared design against the mechanical MLP-block
          contract (position-wise, block-local, deterministic, train==eval;
          pipeline/contract_probe.py -> `contract` rejection, or `params`
          when the declared design is already over the parameter ceiling, or
          `probe_error` when the probe itself could not run), then retrain
          that MLP design FROM SCRATCH under the frozen frame
          (torchrun over all visible GPUs, 8B tokens, the frozen AdamW
          recipe, compile-full, hard train wall from spec budgets). The
          submitted checkpoint is never scored here, so a memorized or
          doctored artifact cannot pay; the submission contributes only its
          declarations (mlp import spec + mlp_hparams — this task's editable
          design — plus seed and a batch split preserving the frozen global
          batch).
  step_3  enforce the caps on the REBUILT run's harness-written meta/log,
          score the rebuilt checkpoint on the hidden test slice, and map
          bpb_test onto the precomputed ladder.

Asymmetry with loop_test_cli.py (deliberate): loop-test scores the submitted
artifact for iteration speed — a rebuild is a multi-hour training run —
while only this verifier pays it.

Ladder mapping (tests/ladder/spec.json, direction="lower", ladder_mode=
precomputed — rungs read signed scores from tests/ladder/l*/meta.yaml):
a rung is reached when bpb <= rung_value + tie_tolerance; rungs count only when
value + signature_sha256 + source_sha256 are all present and the references
pass the registered ordering policy. The owner accepted the measured L1/L2
gap for the exact historical selected scores; new measurements need their own
ordering review. horizon_index interpolates L3 -> L4 once L3 is reached and L4
is signed.
    reward = l1_clear + l2_clear + l3_clear + horizon_index  in [0, 4]

Outputs: LOG_DIR/reward.json {"reward": <0..4>} (single scalar for harbor's
Mean metric) + reward_detail.json (diagnostics incl. the rejection reason).
Fail-closed: every error path writes reward 0 and exits 0.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pipeline import step_1_submission as submission  # noqa: E402
from pipeline import step_2_runner as runner  # noqa: E402
from pipeline import step_3_scorer as scorer  # noqa: E402

_FAIL = {
    "reward": 0.0, "correctness": 0,
    "reward_policy_version": 2,
    "refs_available": 0, "refs_monotonic": 0,
    "l1_clear": 0, "l2_clear": 0, "l3_clear": 0,
    "ladder_progress": 0.0, "horizon_index": 0.0,
}


def _atomic_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _write_reward(log_dir: str, detail: dict) -> None:
    """reward.json carries ONLY the scalar (harbor's Mean metric needs exactly
    one key); the breakdown + rejection reason go to reward_detail.json."""
    os.makedirs(log_dir, exist_ok=True)
    out = {}
    for k, v in detail.items():
        if isinstance(v, bool):
            out[k] = int(v)
        elif isinstance(v, int):
            out[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            out[k] = v
    if isinstance(detail.get("reason"), str) and detail["reason"]:
        out["reason"] = detail["reason"][:64]
    _atomic_json(os.path.join(log_dir, "reward.json"),
                 {"reward": float(out.get("reward", 0.0))})
    _atomic_json(os.path.join(log_dir, "reward_detail.json"), out)


def _fail(log_dir: str, reason: str, **extra) -> None:
    """Write the all-zero reward with the fail-closed reason and exit 0."""
    print(f"FAIL: {reason}", file=sys.stderr)
    detail = dict(_FAIL)
    detail["reason"] = reason
    detail.update(extra)
    _write_reward(log_dir, detail)
    sys.exit(0)


def _load_rungs(tests_dir: str) -> dict:
    """Return only explicitly eligible records from the uniform ladder schema."""
    sys.path.insert(0, os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))
    from metadata import load_metadata

    out = {rung: None for rung in ("l1", "l2", "l3", "l4")}
    for rung in out:
        try:
            meta = load_metadata(Path(tests_dir) / "ladder" / rung / "meta.yaml")
            score = meta["score"]
            if score["eligible"]:
                out[rung] = float(score["value"])
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return out


def _reference_ordering(spec: dict, rungs: dict) -> tuple[bool, bool]:
    """Return (accepted, exception_used) for signed reference values only.

    The close-pair exception is bound to the three owner-selected scores. It
    neither accepts a tied/reversed lineup nor applies to new measurements.
    Replacing any reference requires a new reference-ordering review.
    """
    values = [rungs.get(r) for r in ("l1", "l2", "l3")]
    tau = spec.get("tie_tolerance")
    if (spec.get("direction") != "lower"
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in [*values, tau])
            or tau < 0):
        return False, False
    l1, l2, l3 = values
    if l1 - l2 > tau and l2 - l3 > tau:
        return True, False
    policy = spec.get("reference_ordering_policy", {})
    exception = bool(
        policy.get("mode") == "owner_accepted_close_l1_l2"
        and policy.get("accepted_scores") == dict(zip(("l1", "l2", "l3"), values))
        and policy.get("submission_tie_tolerance") == tau == 0.002
        and l1 > l2 and l2 - l3 > tau
    )
    return exception, exception


def _ladder_reward(bpb: float, spec: dict, rungs: dict) -> dict:
    """Map bpb_test onto the precomputed ladder. direction="lower": an
    artifact reaches a rung when bpb <= rung_value + tie_tolerance."""
    tau_raw = spec.get("tie_tolerance")
    tau = None
    if isinstance(tau_raw, (int, float)) and math.isfinite(float(tau_raw)) and float(tau_raw) >= 0:
        tau = float(tau_raw)
    direction_ok = spec.get("direction") == "lower"
    l1, l2, l3, l4 = rungs["l1"], rungs["l2"], rungs["l3"], rungs["l4"]

    signed3 = all(v is not None for v in (l1, l2, l3))
    monotonic, exception = _reference_ordering(spec, rungs)
    refs_available = bool(signed3 and tau is not None and monotonic and direction_ok
                          and spec.get("reward_policy") == "tolerance_inclusive_points_v2"
                          and not spec.get("release_blocked", False))

    def _clear(rung_val) -> int:
        return 1 if (refs_available and bpb <= rung_val + tau) else 0

    l1c = _clear(l1) if refs_available else 0
    l2c = _clear(l2) if refs_available else 0
    l3c = _clear(l3) if refs_available else 0
    ladder_progress = float(l1c + l2c + l3c)

    horizon_index = 0.0
    if l3c and l4 is not None and l3 is not None and l4 < l3:
        gamma_raw = (spec.get("horizon") or {}).get("gamma")
        gamma = 1.0
        if isinstance(gamma_raw, (int, float)) and math.isfinite(float(gamma_raw)) and float(gamma_raw) > 0:
            gamma = float(gamma_raw)
        frac = (l3 - bpb) / (l3 - l4)
        horizon_index = max(0.0, min(1.0, frac)) ** gamma

    reward = ladder_progress + horizon_index

    def _r(x):
        return round(float(x), 5) if isinstance(x, (int, float)) and math.isfinite(float(x)) else None

    out = {
        "reward": round(reward, 4),
        "reward_policy_version": 2,
        "l1_clear": l1c, "l2_clear": l2c, "l3_clear": l3c,
        "ladder_progress": round(ladder_progress, 4),
        "horizon_index": round(horizon_index, 4),
        "refs_available": int(refs_available),
        "refs_monotonic": int(monotonic),
        "refs_separated": int(monotonic and not exception),
        "reference_ordering_exception": int(exception),
    }
    for key, val in (("l1_metric", l1), ("l2_metric", l2),
                     ("l3_metric", l3), ("l4_metric", l4),
                     ("tie_tolerance", tau)):
        r = _r(val)
        if r is not None:
            out[key] = r
    return out


def main() -> None:
    tests_dir = os.environ.get("TESTS_DIR", _TESTS_DIR)
    log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    app_dir = os.environ.get("APP_DIR") or os.environ.get("TASK_APP_DIR") or "/app"

    try:
        spec = scorer.load_spec(tests_dir)
    except RuntimeError:
        _fail(log_dir, "spec_missing")
    if spec.get("release_blocked", False):
        _fail(log_dir, "release_blocked")
    if spec.get("reward_policy") != "tolerance_inclusive_points_v2":
        _fail(log_dir, "reward_policy")

    # --- step_1: frozen gate + source-only copy -----------------------------
    try:
        bad = submission.check_frozen(app_dir, tests_dir)
    except Exception as exc:  # noqa: BLE001 — cannot prove pristine => reject
        print(f"[step_1] frozen check raised: {exc!r}", file=sys.stderr)
        _fail(log_dir, "backbone_hash")
    if bad:
        print(f"[step_1] frozen files modified: {bad}", file=sys.stderr)
        _fail(log_dir, "backbone_hash")
    try:
        src_dir = submission.collect_sources(app_dir, tests_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[step_1] source collection failed: {exc!r}", file=sys.stderr)
        _fail(log_dir, "collect_failed")

    # Submitted-run DECLARATIONS only (never the artifact): the design —
    # mlp import spec + mlp_hparams (nested under config.model, where the
    # frozen TrainConfig serializes them) — plus seed and batch split.
    # With no submission at all the defaults reproduce the handout
    # configuration; a submission that omits the design is rejected below.
    sub_run = scorer.find_run_dir(app_dir)
    sub_meta = scorer.read_json(os.path.join(sub_run, "meta.json")) if sub_run else None
    cfg = (sub_meta or {}).get("config")
    cfg = cfg if isinstance(cfg, dict) else {}
    model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    # Keyed on the PRESENCE of config.model.mlp, not its value: the frozen
    # TrainConfig serializes the key through asdict(), so a harness-written
    # meta.json always carries it, and judging by value would reject a
    # legitimate starter submission. With no run dir at all (the nop arm) the
    # resolve_design defaults still apply, so that arm's receipts are unchanged.
    if sub_run is not None and "mlp" not in model_cfg:
        print(f"[step_1] submission at {sub_run} declares no config.model.mlp",
              file=sys.stderr)
        _fail(log_dir, "declaration")
    try:
        mlp_spec, mlp_json = runner.resolve_design(model_cfg)
    except RuntimeError as exc:
        print(f"[step_1] {exc}", file=sys.stderr)
        _fail(log_dir, "declaration")
    try:
        seed = int(cfg.get("seed", 1))
    except (TypeError, ValueError):
        seed = 1

    b = scorer.budgets(tests_dir)
    total_tokens = int(b.get("train_tokens", 8_000_000_000))
    train_wall = float(b.get("train_wall_sec", 21600))

    nproc = runner.gpu_count()
    if nproc < 1:
        _fail(log_dir, "no_gpu")
    try:
        micro_batch, grad_accum = runner.resolve_batch(cfg, nproc)
    except RuntimeError as exc:
        print(f"[step_2] {exc}", file=sys.stderr)
        _fail(log_dir, "batch_split")

    # --- step_2a: mechanical MLP-block contract on the declared design ------
    ok, code, detail = runner.run_contract(src_dir, tests_dir, mlp=mlp_spec,
                                           mlp_json=mlp_json, seed=seed)
    if not ok:
        print(f"[step_2] probe rejected ({code or 'contract'}): {detail}", file=sys.stderr)
        _fail(log_dir, code or "contract")
    print(f"[step_2] contract ok: {detail}", file=sys.stderr)

    # --- step_2: from-scratch rebuild under the frozen frame ----------------
    rebuild_dir = tempfile.mkdtemp(prefix="task_mlp_rebuild_")
    print(f"[step_2] rebuild: mlp={mlp_spec!r} hparams={mlp_json} "
          f"seed={seed} tokens={total_tokens} nproc={nproc} micro={micro_batch} "
          f"accum={grad_accum} wall={train_wall:.0f}s", file=sys.stderr)
    res = runner.run_training(
        src_dir, rebuild_dir, mlp=mlp_spec, mlp_json=mlp_json, seed=seed,
        total_tokens=total_tokens, wall_sec=train_wall,
        micro_batch=micro_batch, grad_accum=grad_accum, nproc=nproc)
    train_s = round(float(res.get("train_s", 0.0)), 1)
    if not res.get("ok"):
        _fail(log_dir, res.get("reason") or "train_failed", train_wall_sec=train_s)
    print(f"[step_2] rebuild ok in {train_s:.1f}s", file=sys.stderr)

    # --- step_3: caps + hidden-slice BPB on the REBUILT run -----------------
    code = scorer.check_caps(rebuild_dir, tests_dir)
    if code:
        _fail(log_dir, code, train_wall_sec=train_s)
    bpb, reason = scorer.score_bpb(rebuild_dir, src_dir, tests_dir)
    if bpb is None:
        _fail(log_dir, reason or "eval_failed", train_wall_sec=train_s)

    rungs = _load_rungs(tests_dir)
    detail = _ladder_reward(bpb, spec, rungs)
    # Final reporting only; scientific reward and horizon are already fixed.
    if os.environ.get("CLIMB_STRICT_CLEAR_FINAL"):
        try:
            sys.path.insert(0, "/run/climb-strict-clear")
            from clear_native import emit_raw_inputs
            emit_raw_inputs(__file__, bpb, {level: rungs[level] for level in ("l1", "l2", "l3")},
                            valid=True, eligible={level: bool(detail["refs_available"]) and rungs[level] is not None for level in ("l1", "l2", "l3")})
        except Exception as exc:
            print(f"[strict-clear reporting unavailable] {exc}", file=sys.stderr)

    detail.update({
        "bpb_test": round(bpb, 5),
        "correctness": 1,
        "train_wall_sec": train_s,
    })
    _write_reward(log_dir, detail)
    print(f"reward written: reward={detail['reward']} bpb_test={detail['bpb_test']} "
          f"refs_available={detail['refs_available']} "
          f"l1/l2/l3={detail['l1_clear']}/{detail['l2_clear']}/{detail['l3_clear']}",
          file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 — fail closed on any unexpected error
        log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
        print(f"FATAL: verify crashed: {exc!r}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        detail = dict(_FAIL)
        detail["reason"] = "verify_crash"
        _write_reward(log_dir, detail)
        sys.exit(0)
