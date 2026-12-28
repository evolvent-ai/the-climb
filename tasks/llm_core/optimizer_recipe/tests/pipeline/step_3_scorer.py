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

# Frozen-model parameter count (config.py defaults, SmolLM2-135M shape: tied
# 49152x576 embedding, 30 x (qkv 576x960 GQA + proj 576x576 + SwiGLU
# 3x(576x1536) + 2 norms), final norm). The model is entirely frozen in this
# task ([budgets].param_budget_pct = 0.0): n_params must EQUAL this number —
# the optimizer owns unlimited on-device state but cannot add model params.
BASELINE_PARAMS = 134_515_008
# Frozen frame global batch: 512 sequences x 2048 tokens per optimizer step.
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

    # params: the model is frozen — exact equality with the baseline count.
    try:
        n_params = int(meta.get("n_params"))
    except (TypeError, ValueError):
        return "params"
    if n_params != BASELINE_PARAMS:
        return "params"

    # step_time: mean warm step_ms <= cap ratio x the baseline reference.
    ref = read_json(os.path.join(tests_dir, "_baseline", "step_time.json"))
    try:
        ref_ms = float(ref["step_ms"])
    except (TypeError, KeyError, ValueError):
        return "step_time"
    # 1.7 = tests/ladder/spec.json's step_time_cap_ratio, re-calibrated at the
    # H200 re-anchor. Kept in sync as the default so a spec that lost the key
    # cannot silently enforce the retired 1.35 instead.
    ratio = float(b.get("step_time_cap_ratio", 1.7))
    if not math.isfinite(ref_ms) or ref_ms <= 0:
        return "step_time"
    warm = _warm_step_ms(os.path.join(run_dir, "log.jsonl"))
    if warm is None or not math.isfinite(warm) or warm <= 0 or warm > ratio * ref_ms:
        return "step_time"
    return ""


def locate_eval() -> tuple[str, str] | None:
    """(test.bin, test_meta.json) for the hidden slice: /hidden/eval_fwedu
    only — the prep writes test artifacts straight to the hidden volume, so
    there is no /data fallback by design. TASK_HIDDEN_EVAL_DIR is honoured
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
    """Venv rule: TASK_PREBUILT_VENV, unset -> <app>/.venv, and (this task ships
    the prebuilt /opt venv on PATH, no /app venv) -> sys.executable."""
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
    """(bpb, "") on success, (None, fail-closed code) otherwise. Runs the
    frozen climb.eval_bpb from pythonpath_dir (loop-test: /app, hash-gated;
    verify: the restored source copy) against the hidden test slice, capped at
    [budgets].infer_wall_sec."""
    ev = locate_eval()
    if ev is None:
        return None, "hidden_eval_missing"
    eval_bin, eval_meta = ev
    if not os.path.isfile(os.path.join(run_dir, "ckpt.pt")):
        return None, "no_checkpoint"

    scratch = tempfile.mkdtemp(prefix="task_optrec_score_")
    out_json = os.path.join(scratch, "bpb.json")
    py = scoring_python(pythonpath_dir)
    trusted = os.path.join(scratch, "trusted")
    shutil.copytree(os.path.join(tests_dir, "_handout", "climb"), os.path.join(trusted, "climb"))
    with open(os.path.join(trusted, "climb", "__init__.py"), "w") as file:
        file.write("")
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp",
           "PYTHONPATH": trusted, "OMP_NUM_THREADS": "4", "CUDA_VISIBLE_DEVICES": "0"}
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    wall = float(budgets(tests_dir).get("infer_wall_sec", 600))
    cmd = [py, "-m", "climb.eval_bpb", "--ckpt", run_dir,
           "--eval-bin", eval_bin, "--eval-meta", eval_meta, "--out", out_json]
    try:
        proc = subprocess.run(
            cmd, cwd=trusted, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=wall)
    except subprocess.TimeoutExpired:
        shutil.rmtree(scratch, ignore_errors=True)
        return None, "infer_wall"
    except OSError:
        shutil.rmtree(scratch, ignore_errors=True)
        return None, "eval_failed"
    try:
        if proc.returncode != 0:
            tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-5:]
            print("[score] eval failed: " + " | ".join(tail), file=sys.stderr)
            return None, "eval_failed"
        rec = read_json(out_json)
        try:
            meta = read_json(eval_meta)
            n_tokens, n_bytes = meta["n_tokens"], meta["n_bytes"]
            # uint16 stream length, metadata length and actual scored targets
            # must agree. A finite BPB alone does not establish any coverage.
            stream_bytes = os.path.getsize(eval_bin)
            if (type(n_tokens) is not int or n_tokens < 2
                    or stream_bytes != 2 * n_tokens
                    or type(n_bytes) is not int or n_bytes <= 0
                    or type(rec["n_tokens"]) is not int
                    or rec["n_tokens"] != n_tokens - 1
                    or type(rec["n_bytes"]) is not int
                    or rec["n_bytes"] != n_bytes):
                return None, "eval_failed"
            nll = float(rec["nll_sum"])
            bpb = float(rec["bpb"])
            if (not math.isfinite(nll) or nll < 0
                    or not math.isfinite(bpb) or bpb < 0
                    or bpb != round(nll / (math.log(2) * n_bytes), 5)):
                return None, "eval_failed"
        except (OSError, TypeError, KeyError, ValueError, OverflowError):
            return None, "eval_failed"
        return bpb, ""
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
