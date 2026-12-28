"""Step 3 — cap enforcement + hidden-split tau on a run directory.

A run directory is <out-dir> as written by the frozen trainer: ckpt/step_latest
(HF checkpoint), log.jsonl (curve with step_ms), meta.json (the record). This
step (1) enforces the task caps from the harness-written records, (2) scores
the checkpoint on the HIDDEN prompt split with the frozen evaluator
(python -m deepspec.evaluate), (3) returns tau_macro + the per-benchmark rows.

Shared by loop-test (SUBMITTED run dir — fast feedback that trusts the harness-
written records) and verify (REBUILT run dir — the authoritative path).

Rejection codes (instruction.md hard limits): frozen_hash | budget | params |
step_time | shape_contract | eval_wall, plus fail-closed codes (no_submission,
no_checkpoint, hidden_prompts_missing, eval_failed). Fail closed always.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WARM_STEP_MIN = 100      # log.jsonl step_ms at step <= this is compile/warmup
EXPECTED_STEPS = 1255    # 5 epochs x floor(128797 / 512) = 5 x 251
EXPECTED_SAMPLES_PER_EPOCH = 128_512
GLOBAL_BATCH = 512
REQUIRED_TRAIN_JSONL = "/data/train/corpus_130k_filtered.jsonl"
BENCHMARKS = ["gsm8k", "math500", "aime25", "humaneval", "mbpp",
              "livecodebench", "mt-bench", "alpaca", "arena-hard-v2"]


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


def find_ckpt(run_dir: str) -> str | None:
    cand = os.path.join(run_dir, "ckpt", "step_latest")
    if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "config.json")):
        return os.path.realpath(cand)
    return None


def find_run_dir(app_dir: str) -> str | None:
    """Submission convention: /app/submission/ wins; else the newest /app/runs/*
    that has a ckpt/step_latest."""
    sub = os.path.join(app_dir, "submission")
    if os.path.isdir(sub) and find_ckpt(sub):
        return sub
    runs = os.path.join(app_dir, "runs")
    best, best_m = None, -1.0
    if os.path.isdir(runs):
        for name in sorted(os.listdir(runs)):
            d = os.path.join(runs, name)
            ck = find_ckpt(d) if os.path.isdir(d) else None
            if ck:
                m = os.path.getmtime(os.path.join(ck, "config.json"))
                if m > best_m:
                    best, best_m = d, m
    return best


def _warm_step_ms(log_path: str) -> float | None:
    recs = []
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
                if isinstance(rec, dict) and rec.get("step_ms") is not None:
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
    warm.sort()
    return warm[len(warm) // 2]   # median: robust to checkpoint-write spikes


def check_caps(run_dir: str, tests_dir: str) -> str:
    """'' when every cap passes, else the rejection code (fail closed)."""
    b = budgets(tests_dir)
    meta = read_json(os.path.join(run_dir, "meta.json"))
    if not isinstance(meta, dict):
        return "budget"
    # budget: the full frozen schedule on the frozen corpus.
    try:
        rec = meta.get("recipe") or {}
        data = meta.get("data") or {}
        budget_ok = (
            int(meta.get("steps_completed")) == int(b.get("train_steps", EXPECTED_STEPS))
            and int(meta.get("max_train_steps")) == int(b.get("train_steps", EXPECTED_STEPS))
            and int(rec.get("global_batch_size")) == GLOBAL_BATCH
            and int(data.get("samples_per_epoch")) == int(b.get("samples_per_epoch", EXPECTED_SAMPLES_PER_EPOCH))
            and os.path.normpath(str(data.get("train_data_path", ""))) == REQUIRED_TRAIN_JSONL
        )
    except (TypeError, ValueError):
        budget_ok = False
    if not budget_ok:
        return "budget"
    # params: trainable draft parameters (the frozen embed/lm_head copies are excluded).
    try:
        n_trainable = int(meta.get("n_params_trainable"))
    except (TypeError, ValueError):
        return "params"
    if n_trainable > int(b.get("param_trainable_cap", 170_000_000)):
        return "params"
    # step_time: median warm step_ms <= ratio x the starter's reference on this harness.
    ref = read_json(os.path.join(tests_dir, "_baseline", "step_time.json"))
    try:
        ref_ms = float(ref["step_ms"])
    except (TypeError, KeyError, ValueError):
        return "step_time"
    ratio = float(b.get("step_time_cap_ratio", 1.6))
    if not math.isfinite(ref_ms) or ref_ms <= 0:
        return "step_time"
    warm = _warm_step_ms(os.path.join(run_dir, "log.jsonl"))
    if warm is None or not math.isfinite(warm) or warm <= 0 or warm > ratio * ref_ms:
        return "step_time"
    return ""


def locate_hidden_prompts(tests_dir: str) -> str | None:
    """Hidden prompt split: the grader-only volume first, then the repo copy under
    tests/ (never present in /app). None => caller fails closed."""
    dirs = []
    if os.environ.get("TASK_INTERNAL_ALLOW_ALT_EVAL") == "1" and os.environ.get("TASK_HIDDEN_PROMPTS_DIR"):
        dirs.append(os.environ["TASK_HIDDEN_PROMPTS_DIR"])
    dirs += ["/hidden/eval_prompts", os.path.join(tests_dir, "eval_prompts_hidden")]
    for d in dirs:
        if all(os.path.isfile(os.path.join(d, f"{b}.jsonl")) for b in BENCHMARKS):
            return d
    return None


def scoring_python(app_dir: str) -> str:
    venv = os.environ.get("TASK_PREBUILT_VENV")
    candidates = []
    if venv:
        candidates.append(os.path.join(venv, "bin", "python"))
    candidates.append(os.path.join(app_dir, ".venv", "bin", "python"))
    for cand in candidates:
        if os.path.isfile(cand) or os.path.islink(cand):
            return cand
    return sys.executable


def subproc_env(pythonpath_dir: str) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = pythonpath_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("HOME", "/tmp")           # triton/inductor caches
    env.pop("MASTER_PORT", None)              # a fresh rendezvous port per launch
    return env


def score_tau(run_dir: str, pythonpath_dir: str, tests_dir: str, *, evidence_dir=None) -> tuple[float | None, str, dict]:
    """(tau_macro, "", rows) on success; (None, code, {}) otherwise. Runs the
    frozen evaluator from pythonpath_dir (loop-test: /app, hash-gated; verify: the
    restored source copy) on the hidden split, capped at infer_wall_sec."""
    prompts = locate_hidden_prompts(tests_dir)
    if prompts is None:
        return None, "hidden_prompts_missing", {}
    ckpt = find_ckpt(run_dir)
    if ckpt is None:
        return None, "no_checkpoint", {}
    scratch = tempfile.mkdtemp(prefix="task_specdec_score_")
    out_json = os.path.join(scratch, "tau.json")
    from . import step_1_submission as submission
    source = submission.collect_sources(pythonpath_dir, tests_dir)
    # The raw checkpoint is grader-private. A trusted subprocess normalizes it
    # before exposing a separate canonical copy to any candidate Python.
    from .checkpoint_contract import CheckpointError, capture_checkpoint
    staged_checkpoint = Path(scratch)/'captured_checkpoint'
    try:
        captured = capture_checkpoint(ckpt, staged_checkpoint)
    except (OSError, CheckpointError):
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(source, ignore_errors=True)
        return None, 'params', {}
    py = scoring_python(source)
    env = subproc_env(os.path.join(tests_dir, '_handout'))
    env['OMP_NUM_THREADS'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    wall = float(budgets(tests_dir).get("infer_wall_sec", 2700))
    cmd = [py, '-I', os.path.join(tests_dir, 'pipeline', 'isolated_evaluate.py'),
           '--source', source, "--package", "draft_algo", "--ckpt", str(staged_checkpoint),
           "--prompts-dir", prompts, "--out-json", out_json]
    try:
        proc = subprocess.run(cmd, cwd=tests_dir, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=wall)
    except subprocess.TimeoutExpired:
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(source, ignore_errors=True)
        return None, "eval_wall", {}
    except OSError:
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(source, ignore_errors=True)
        return None, "eval_failed", {}
    try:
        if evidence_dir is not None:
            evidence = Path(evidence_dir)
            evidence.mkdir(parents=True, exist_ok=True)
            (evidence/'eval.stdout.log').write_bytes(proc.stdout)
            (evidence/'eval.stderr.log').write_bytes(proc.stderr)
            (evidence/'checkpoint_capture.json').write_text(json.dumps(captured, indent=2))
            if os.path.isfile(out_json):
                shutil.copyfile(out_json, evidence/'tau.json')
        rec = read_json(out_json)
        if proc.returncode != 0 or not isinstance(rec, dict):
            tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-6:]
            print("[score] eval failed: " + " | ".join(tail), file=sys.stderr)
            return None, "eval_failed", {}
        if rec.get("rejection"):
            print(f"[score] rejected: {rec['rejection']}", file=sys.stderr)
            return None, ('params' if rec['rejection'] == 'params' else 'shape_contract'), {}
        tau = float(rec["tau_macro"])
        if not math.isfinite(tau):
            return None, "eval_failed", {}
        rows = {r["dataset"]: float(r["acceptance_length"]) for r in rec.get("rows", [])}
        timing = rec.get("timing") or {}
        return tau, "", {"rows": rows, "timing": timing}
    except (TypeError, KeyError, ValueError):
        return None, "eval_failed", {}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(source, ignore_errors=True)
