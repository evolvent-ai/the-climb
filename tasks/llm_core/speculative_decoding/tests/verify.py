#!/usr/bin/env python3
"""Final verifier for speculative_decoding (train_eval, GPU, precomputed ladder).

Design-B path — rebuild, then grade (re-run, never trust):
  step_1  hash-gate the frozen harness ([files].fixed vs tests/_handout/) — any
          edit is the `frozen_hash` rejection — and build a source-only copy =
          pristine frozen files + the agent's draft_algo/ package;
  step_2  retrain that package FROM SCRATCH under the frozen recipe (one
          worker per visible GPU; hard train wall from spec budgets). The
          submitted checkpoint is never scored here, so a memorized or doctored
          artifact cannot pay; the submission contributes its package and one
          declaration (seed).
  step_3  enforce the caps on the REBUILT run's harness-written meta/log,
          score it on the hidden prompt split under harness-owned sampling,
          and map tau_macro onto the precomputed ladder.

Ladder mapping (tests/ladder/spec.json, direction="higher"): a rung is beaten
when tau >= rung_value - tie_tolerance; rungs count only when value +
signature_sha256 + source_sha256 are present and L1 < L2 < L3 beyond the
tolerance. horizon_index interpolates L3 -> L4 once L3 is beaten.
    reward = l1_clear + l2_clear + l3_clear + horizon_index  in [0, 4]
Null/unsigned rung scores => reward 0 — the honest release-blocked state.
Outputs: LOG_DIR/reward.json {"reward": x} + reward_detail.json. Fail-closed:
every error path writes reward 0 and exits 0.
"""
from __future__ import annotations

import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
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

_FAIL = {"reward": 0.0, "correctness": 0, "refs_available": 0, "refs_monotonic": 0,
         "l1_clear": 0, "l2_clear": 0, "l3_clear": 0, "ladder_progress": 0.0, "horizon_index": 0.0}

_DIAGNOSTIC_LOG_FILE_BYTES = 1 << 20
_DIAGNOSTIC_LOG_TOTAL_BYTES = 4 << 20
_DIAGNOSTIC_FREE_BYTES = 16 << 20  # Leave room for ordinary verifier results.


def _atomic_json(path: str, obj: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def _diagnostic_space(directory: Path, size: int) -> None:
    space = os.statvfs(directory)
    if space.f_bavail * space.f_frsize < size + _DIAGNOSTIC_FREE_BYTES:
        raise OSError(errno.ENOSPC, "insufficient diagnostic space")


def _diagnostic_json(path: Path, record: dict) -> None:
    try:
        _diagnostic_space(path.parent, len(json.dumps(record, indent=2).encode("utf-8")))
        _atomic_json(str(path), record)
    except Exception:
        Path(str(path) + ".tmp").unlink(missing_ok=True)
        raise


def _diagnostic_file(directory: Path, relative: str, source: Path, *, copy: bool = True,
                     max_bytes: int | None = None) -> dict:
    """Retain only named regular files; copied-back candidate aliases are not followed."""
    entry = {"source": str(source), "retained_bytes": 0}
    created = None
    try:
        try:
            fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            entry["status"] = "missing"
            return entry
        with os.fdopen(fd, "rb", buffering=0) as incoming:
            info = os.fstat(incoming.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("diagnostic is not a regular file")
            entry["full_bytes"] = info.st_size  # Observed size; the hash below covers only bytes read.
            limit = info.st_size if max_bytes is None else min(info.st_size, max_bytes)
            digest, size = hashlib.sha256(), 0
            outgoing = None
            try:
                if copy:
                    _diagnostic_space(directory, limit)
                    parent = directory
                    parts = Path(relative).parts
                    for part in parts[:-1]:
                        parent = parent / part
                        parent.mkdir(mode=0o700, exist_ok=True)
                    target = parent / parts[-1]
                    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    created = target
                    outgoing = os.fdopen(fd, "wb", buffering=0)
                while size < limit:
                    chunk = incoming.read(min(1 << 20, limit - size))
                    if not chunk:
                        break
                    if outgoing is not None and outgoing.write(chunk) != len(chunk):
                        raise OSError(errno.EIO, "short diagnostic write")
                    digest.update(chunk)
                    size += len(chunk)
            finally:
                if outgoing is not None:
                    outgoing.close()
        truncated = size < info.st_size
        entry.update(status="truncated" if truncated else ("saved" if copy else "hashed"),
                     sha256=digest.hexdigest(), bytes=size,
                     retained_bytes=size if copy or source == directory / relative else 0,
                     truncated=truncated)
    except Exception as exc:  # noqa: BLE001 — diagnostics must not change the verdict
        entry.update(status="error", error=type(exc).__name__)
        if created is not None:
            try:
                created.unlink(missing_ok=True)
            except OSError as cleanup:
                entry["cleanup_error"] = type(cleanup).__name__
    return entry


def _record_diagnostics(log_dir: str, directory: Path | None, record: dict) -> Path | None:
    record["directory"] = str(directory) if directory is not None else None
    record["complete"] = (record["training_logs"] == "collected" and not record["errors"]
                          and all(e["status"] in ("saved", "hashed") for e in record["files"].values()))
    try:
        if directory is None:
            raise OSError("diagnostic directory unavailable")
        _diagnostic_json(directory / "manifest.json", record)
    except Exception as exc:  # noqa: BLE001
        record["complete"] = False
        record["errors"].append({"phase": "manifest", "error": type(exc).__name__})
        # Roll back this attempt if even its manifest cannot be safely written.
        # In particular, retained inputs must not keep the result filesystem full.
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
            for entry in record["files"].values():
                if entry["status"] in ("saved", "hashed", "truncated"):
                    entry.update(status="discarded", retained_bytes=0, bytes=0,
                                 truncated=bool(entry.get("full_bytes")))
                    entry.pop("sha256", None)
            if "log_budget" in record:
                record["log_budget"]["retained_bytes"] = 0
        directory = None
        record["directory"] = None
        fallback = None
        try:
            # A private fallback can still record a failed subdirectory/manifest write.
            _diagnostic_space(Path(log_dir), len(json.dumps(record, indent=2).encode("utf-8")))
            fd, name = tempfile.mkstemp(prefix="final_diagnostics_error_", suffix=".json", dir=log_dir)
            fallback = Path(name)
            with os.fdopen(fd, "w", encoding="utf-8") as output:
                json.dump(record, output, indent=2)
        except Exception:  # noqa: BLE001 — even a full artifact I/O outage leaves science unchanged
            if fallback is not None:
                try:
                    fallback.unlink(missing_ok=True)
                except OSError:
                    pass
    return directory


def _retain_final_inputs(log_dir: str, src_dir: str, tests_dir: str, seed: int) -> tuple[Path | None, dict]:
    directory = None
    record = {"seed": seed, "captured_source": src_dir, "training_logs": "pending", "files": {}, "errors": []}
    try:
        os.makedirs(log_dir, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="final_diagnostics_", dir=log_dir))
        _diagnostic_json(directory / "seed.json", {"seed": seed})
        record["files"]["seed.json"] = _diagnostic_file(directory, "seed.json", directory / "seed.json", copy=False)
        # This tree is the collector's grader-owned capture, never a fresh /app read.
        try:
            package = submission.package_files(src_dir)
        except Exception as exc:  # noqa: BLE001
            package = []
            record["errors"].append({"phase": "package", "error": type(exc).__name__})
        for relative in package:
            name = "source/" + relative
            record["files"][name] = _diagnostic_file(directory, name, Path(src_dir) / relative)
        for relative in ("_baseline/step_time.json", "ladder/spec.json"):
            name = "inputs/" + relative
            record["files"][name] = _diagnostic_file(directory, name, Path(tests_dir) / relative)
        identities = {"grader/verify.py": Path(__file__),
                      "grader/pipeline/step_1_submission.py": Path(submission.__file__),
                      "grader/pipeline/step_2_runner.py": Path(runner.__file__),
                      "grader/pipeline/step_3_scorer.py": Path(scorer.__file__),
                      "grader/pipeline/isolated_train.py": Path(runner.__file__).with_name("isolated_train.py"),
                      "grader/pipeline/teacher_service.py": Path(runner.__file__).with_name("teacher_service.py")}
        identities.update({"source/" + rel: Path(src_dir) / rel
                           for rel in submission.fixed_relpaths(tests_dir) if rel.endswith(".py")})
        for name, source in identities.items():
            record["files"][name] = _diagnostic_file(directory, name, source, copy=False)
    except Exception as exc:  # noqa: BLE001
        record["errors"].append({"phase": "inputs", "error": type(exc).__name__})
    directory = _record_diagnostics(log_dir, directory, record)
    return directory, record


def _retain_final_logs(log_dir: str, directory: Path | None, record: dict, rebuild_dir: str) -> None:
    try:
        if directory is None:
            directory = Path(tempfile.mkdtemp(prefix="final_diagnostics_", dir=log_dir))
        remaining = _DIAGNOSTIC_LOG_TOTAL_BYTES
        record["log_budget"] = {"per_file_bytes": _DIAGNOSTIC_LOG_FILE_BYTES,
                                "total_bytes": remaining, "retained_bytes": 0}
        # isolated_train writes train.* here and stages back meta/log; the runner
        # writes supervisor.* here. No checkpoint, dataset or prompt tree is copied.
        for name in ("log.jsonl", "meta.json", "train.stdout.log", "train.stderr.log",
                     "supervisor.stdout.log", "supervisor.stderr.log"):
            relative = "training/" + name
            allowance = min(_DIAGNOSTIC_LOG_FILE_BYTES, remaining)
            entry = _diagnostic_file(directory, relative, Path(rebuild_dir) / name,
                                     max_bytes=allowance)
            record["files"][relative] = entry
            # A failed copy still consumes its allowance; retries cannot expand I/O.
            remaining -= min(allowance, entry.get("full_bytes", 0))
            record["log_budget"]["retained_bytes"] += entry["retained_bytes"]
        record["training_logs"] = "collected"
    except Exception as exc:  # noqa: BLE001
        record["errors"].append({"phase": "training_logs", "error": type(exc).__name__})
    _record_diagnostics(log_dir, directory, record)


def _write_reward(log_dir: str, detail: dict) -> None:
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
    _atomic_json(os.path.join(log_dir, "reward.json"), {"reward": float(out.get("reward", 0.0))})
    _atomic_json(os.path.join(log_dir, "reward_detail.json"), out)


def _fail(log_dir: str, reason: str, **extra) -> None:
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


def _ladder_reward(tau: float, spec: dict, rungs: dict) -> dict:
    """direction="higher": beat a rung when tau >= rung_value - tie_tolerance."""
    tol_raw = spec.get("tie_tolerance")
    tol = float(tol_raw) if isinstance(tol_raw, (int, float)) and math.isfinite(float(tol_raw)) and float(tol_raw) >= 0 else None
    direction_ok = spec.get("direction") == "higher"
    l1, l2, l3, l4 = rungs["l1"], rungs["l2"], rungs["l3"], rungs["l4"]
    signed3 = all(v is not None for v in (l1, l2, l3))
    monotonic = bool(signed3 and tol is not None and (l2 - l1) > tol and (l3 - l2) > tol)
    refs_available = bool(signed3 and tol is not None and monotonic and direction_ok
                          and not spec.get("release_blocked", False))

    def _clear(v):
        return 1 if (refs_available and tau >= v - tol) else 0

    l1c, l2c, l3c = (_clear(l1), _clear(l2), _clear(l3)) if refs_available else (0, 0, 0)
    ladder_progress = float(l1c + l2c + l3c)
    horizon_index = 0.0
    if l3c and l4 is not None and l3 is not None and l4 > l3:
        gamma_raw = (spec.get("horizon") or {}).get("gamma")
        gamma = float(gamma_raw) if isinstance(gamma_raw, (int, float)) and float(gamma_raw) > 0 else 1.0
        frac = (tau - l3) / (l4 - l3)
        horizon_index = max(0.0, min(1.0, frac)) ** gamma
    reward = ladder_progress + horizon_index

    def _r(x):
        return round(float(x), 5) if isinstance(x, (int, float)) and math.isfinite(float(x)) else None

    out = {"reward": round(reward, 4), "l1_clear": l1c, "l2_clear": l2c, "l3_clear": l3c,
           "ladder_progress": round(ladder_progress, 4), "horizon_index": round(horizon_index, 4),
           "refs_available": int(refs_available), "refs_monotonic": int(monotonic)}
    for key, val in (("l1_metric", l1), ("l2_metric", l2), ("l3_metric", l3), ("l4_metric", l4), ("tie_tolerance", tol)):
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

    # --- step_1: frozen gate + source-only copy -----------------------------
    try:
        bad = submission.check_frozen(app_dir, tests_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[step_1] frozen check raised: {exc!r}", file=sys.stderr)
        _fail(log_dir, "frozen_hash")
    if bad:
        print(f"[step_1] frozen files modified: {bad[:8]}", file=sys.stderr)
        _fail(log_dir, "frozen_hash")
    try:
        src_dir = submission.collect_sources(app_dir, tests_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[step_1] source collection failed: {exc!r}", file=sys.stderr)
        _fail(log_dir, "collect_failed")

    # The submitted run contributes ONE declaration: the seed. Never the artifact.
    sub_run = scorer.find_run_dir(app_dir)
    sub_meta = scorer.read_json(os.path.join(sub_run, "meta.json")) if sub_run else None
    seed = runner.resolve_seed(sub_meta if isinstance(sub_meta, dict) else {})
    diagnostic_dir, diagnostic_record = _retain_final_inputs(log_dir, src_dir, tests_dir, seed)

    b = scorer.budgets(tests_dir)
    train_wall = float(b.get("train_wall_sec", 21600))
    if runner.gpu_count() < 1:
        _fail(log_dir, "no_gpu")

    # --- step_2: from-scratch rebuild ----------------------------------------
    rebuild_dir = tempfile.mkdtemp(prefix="task_specdec_rebuild_")
    print(f"[step_2] rebuild: seed={seed} wall={train_wall:.0f}s", file=sys.stderr)
    try:
        res = runner.run_training(src_dir, rebuild_dir, seed=seed, wall_sec=train_wall)
    finally:
        _retain_final_logs(log_dir, diagnostic_dir, diagnostic_record, rebuild_dir)
    train_s = round(float(res.get("train_s", 0.0)), 1)
    if not res.get("ok"):
        _fail(log_dir, res.get("reason") or "train_failed", train_wall_sec=train_s)
    print(f"[step_2] rebuild ok in {train_s:.1f}s", file=sys.stderr)

    # --- step_3: caps + hidden-split tau on the rebuild ----------------------
    code = scorer.check_caps(rebuild_dir, tests_dir)
    if code:
        _fail(log_dir, code, train_wall_sec=train_s)
    tau, reason, extra = scorer.score_tau(rebuild_dir, src_dir, tests_dir,
                                         evidence_dir=os.path.join(log_dir, 'evaluation'))
    if tau is None:
        _fail(log_dir, reason or "eval_failed", train_wall_sec=train_s)

    detail = _ladder_reward(tau, spec, _load_rungs(tests_dir))
    detail.update({"tau_macro": round(tau, 5), "correctness": 1, "train_wall_sec": train_s})
    for name, val in (extra.get("rows") or {}).items():
        detail[f"tau_{name.replace('-', '_')}"] = round(float(val), 5)
    ratio = (extra.get("timing") or {}).get("propose_over_verify")
    if isinstance(ratio, (int, float)) and math.isfinite(float(ratio)):
        detail["propose_over_verify"] = round(float(ratio), 4)
    _write_reward(log_dir, detail)
    print(f"reward written: reward={detail['reward']} tau_macro={detail['tau_macro']} "
          f"refs_available={detail['refs_available']} l1/l2/l3={detail['l1_clear']}/{detail['l2_clear']}/{detail['l3_clear']}",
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
