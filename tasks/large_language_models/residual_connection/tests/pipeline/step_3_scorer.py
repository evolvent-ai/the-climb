"""Caps and hidden BPB evaluation of freshly reproduced training outputs.
Shared by loop-test and final verification.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

from .model_contract import validate_model_config

# Frozen-model parameter count (config.py defaults, SmolLM2-135M shape: tied
# 49152x576 embedding, 30 x (qkv 576x960 GQA + proj 576x576 + SwiGLU
# 3x(576x1536) + 2 norms), final norm). The [budgets].param_budget_pct cap is
# applied to this number.
BASELINE_PARAMS = 134_515_008
# Frozen recipe global batch: 512 sequences x 2048 tokens per optimizer step.
# Micro-batch/grad-accum splits are free, the product is not (instruction.md).
GLOBAL_BATCH_TOKENS = 1_048_576
# log.jsonl step_ms records at step <= this are compile/warmup, not "warm".
WARM_STEP_MIN = 100

_REQUIRED_TRAIN_DATA_DIR = "/data/fwedu_train"


def read_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_spec(tests_dir: str) -> dict:
    spec = read_json(os.path.join(tests_dir, "ladder", "spec.json"))
    if not isinstance(spec, dict):
        raise RuntimeError("tests/ladder/spec.json missing or unparseable")
    return spec


def budgets(tests_dir: str) -> dict:
    b = load_spec(tests_dir).get("budgets")
    return b if isinstance(b, dict) else {}


def find_run_dir(app_dir: str) -> str | None:
    """Submission convention: /app/submission/ wins; else the newest
    /app/runs/* dir (by ckpt.pt mtime) that has a ckpt.pt."""
    sub = os.path.join(app_dir, "submission")
    if os.path.isdir(sub):
        return sub
    runs = os.path.join(app_dir, "runs")
    best, best_m = None, -1.0
    if os.path.isdir(runs):
        for name in sorted(os.listdir(runs)):
            d = os.path.join(runs, name)
            ck = os.path.join(d, "ckpt.pt")
            if os.path.isdir(d) and os.path.isfile(ck):
                m = os.path.getmtime(ck)
                if m > best_m:
                    best, best_m = d, m
    return best


def _warm_step_ms(log_path: str) -> float | None:
    """Mean of warm step_ms records (step > WARM_STEP_MIN) from log.jsonl.
    Falls back to all-but-first, then last, for short probe-length logs;
    None when there is no step_ms record at all."""
    recs: list[tuple[int, float]] = []
    try:
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict) and "step_ms" in rec:
                    try:
                        recs.append((int(rec.get("step", 0)), float(rec["step_ms"])))
                    except (TypeError, ValueError):
                        continue
    except OSError:
        return None
    if not recs:
        return None
    warm = [v for s, v in recs if s > WARM_STEP_MIN]
    if not warm:
        warm = [v for _s, v in recs[1:]] or [recs[-1][1]]
    return sum(warm) / len(warm)


def check_caps(run_dir: str, tests_dir: str) -> str:
    """'' when every cap passes, else the rejection code. Fail closed: a cap
    that cannot be verified from the harness records rejects with its code."""
    b = budgets(tests_dir)
    meta = read_json(os.path.join(run_dir, "meta.json"))
    if not isinstance(meta, dict):
        return "budget"  # token budget unverifiable without meta.json
    cfg = meta.get("config") if isinstance(meta.get("config"), dict) else {}

    try:
        validate_model_config(cfg.get("model"))
    except ValueError:
        return "model_config"

    # budget: full 8B-token run under the frozen global batch, /data/fwedu_train
    # only. train.py serves floor(total_tokens / tokens_per_step) steps, so the
    # served count is the exact floor multiple (7 999 586 304), not a round 8e9.
    train_tokens = int(b.get("train_tokens", 8_000_000_000))
    expected_served = (train_tokens // GLOBAL_BATCH_TOKENS) * GLOBAL_BATCH_TOKENS
    try:
        budget_ok = (
            int(cfg.get("total_tokens", -1)) == train_tokens
            and int(meta.get("tokens_per_step")) == GLOBAL_BATCH_TOKENS
            and int(meta.get("tokens_served")) == expected_served
            and os.path.normpath(str(cfg.get("data_dir", ""))) == _REQUIRED_TRAIN_DATA_DIR
        )
    except (TypeError, ValueError):
        budget_ok = False
    if not budget_ok:
        return "budget"

    # params: total <= baseline + param_budget_pct%.
    pct = float(b.get("param_budget_pct", 3.0))
    try:
        n_params = int(meta.get("n_params"))
    except (TypeError, ValueError):
        return "params"
    if n_params > int(BASELINE_PARAMS * (1.0 + pct / 100.0)):
        return "params"

    # step_time: mean warm step_ms <= cap ratio x the baseline reference.
    ref = read_json(os.path.join(tests_dir, "_baseline", "step_time.json"))
    try:
        ref_ms = float(ref["step_ms"])
    except (TypeError, KeyError, ValueError):
        return "step_time"
    ratio = float(b.get("step_time_cap_ratio", 2.1))
    if not math.isfinite(ref_ms) or ref_ms <= 0:
        return "step_time"
    warm = _warm_step_ms(os.path.join(run_dir, "log.jsonl"))
    if warm is None or not math.isfinite(warm) or warm <= 0 or warm > ratio * ref_ms:
        return "step_time"
    return ""


def locate_eval() -> tuple[str, str] | None:
    """(test.bin, test_meta.json) for the hidden slice: /hidden/eval_fwedu
    only — the v3 prep writes test artifacts straight to the hidden volume,
    so there is no /data fallback by design. TASK_HIDDEN_EVAL_DIR is honoured
    only under TASK_INTERNAL_ALLOW_ALT_EVAL=1 (selfcheck fixture). None =>
    caller fails closed."""
    dirs: list[str] = []
    if (os.environ.get("TASK_INTERNAL_ALLOW_ALT_EVAL") == "1"
            and os.environ.get("TASK_HIDDEN_EVAL_DIR")):
        dirs.append(os.environ["TASK_HIDDEN_EVAL_DIR"])
    dirs += ["/hidden/eval_fwedu"]
    for d in dirs:
        b, m = os.path.join(d, "test.bin"), os.path.join(d, "test_meta.json")
        if os.path.isfile(b) and os.path.isfile(m):
            return b, m
    return None


def scoring_python(app_dir: str) -> str:
    """AUTHORING venv rule: TASK_PREBUILT_VENV, unset -> <app>/.venv, and (this
    task ships system python, no venv) -> sys.executable."""
    venv = os.environ.get("TASK_PREBUILT_VENV")
    candidates = []
    if venv:
        candidates.append(os.path.join(venv, "bin", "python"))
    candidates.append(os.path.join(app_dir, ".venv", "bin", "python"))
    for cand in candidates:
        if os.path.isfile(cand) or os.path.islink(cand):
            return cand
    return sys.executable


def score_bpb(run_dir: str, pythonpath_dir: str, tests_dir: str) -> tuple[float | None, str]:
    """Compute BPB in the trusted parent from sandboxed hidden-state predictions.

    Candidate code receives input tokens only. Targets, byte counts and the
    frozen LM-head computation stay in the parent. The entire scoring stage
    is bounded by [budgets].infer_wall_sec.
    """
    ev = locate_eval()
    if ev is None:
        return None, "hidden_eval_missing"
    eval_bin, eval_meta = ev
    if not os.path.isfile(os.path.join(run_dir, "ckpt.pt")):
        return None, "no_checkpoint"

    from .prediction_score import score
    try:
        value = score(run_dir, pythonpath_dir, tests_dir, "residual_connection", eval_bin, eval_meta,
                      scoring_python(pythonpath_dir), float(budgets(tests_dir).get("infer_wall_sec", 600)))
        if not math.isfinite(value):
            return None, "eval_failed"
        return value, ""
    except subprocess.TimeoutExpired:
        return None, "infer_wall"
    except Exception as error:
        print(f"[score] prediction failed: {error!r}", file=sys.stderr)
        return None, "eval_failed"
