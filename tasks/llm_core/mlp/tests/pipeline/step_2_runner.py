"""Frozen training invocation through interface.py and the shared candidate executor.
Shared by loop-test and final verification.
"""
from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import shutil
import tempfile
import sys
import time

from . import step_3_scorer as scorer

_MAX_SPEC_CHARS = 200
_MAX_HPARAMS_CHARS = 4000
_CANDIDATE_EXEC = os.path.join(
    os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py")
_VENV_DIR = os.environ.get("TASK_PREBUILT_VENV", "/opt/mlp-venv")
_TRAIN_DATA_DIR = "/data"
#: Bounded stderr kept from a failed rebuild (bytes). Sized for torchrun's
#: whole multi-rank traceback block, matching dfa_optimization's verify.py.
_STDERR_TAIL_BYTES = 16000


_DIAGNOSTIC_FILE_BYTES = 1 << 20
_DIAGNOSTIC_TOTAL_BYTES = 4 << 20
_DIAGNOSTIC_FREE_BYTES = 16 << 20  # Reserve space for ordinary verifier results.


def _retain_training_diagnostics(log_dir: str, src_dir: str, out_dir: str,
                                 cmd: list[str] | None, result: dict, *, outcome: str,
                                 timeout: float, proc=None, error=None) -> None:
    """Best-effort final evidence, after timing; never a scoring input.

    These limits cover the durable copy, not the executor's earlier staging I/O.
    """
    directory = None
    record = {
        "schema_version": 1, "complete": False, "attempt": None,
        "source": {"src_dir": src_dir, "out_dir": out_dir,
                   "runner": os.path.abspath(__file__), "candidate_executor": _CANDIDATE_EXEC},
        "requested_command": cmd, "requested_timeout_sec": timeout,
        "outcome": outcome, "result": dict(result),
        "returncode": proc.returncode if proc is not None else None,
        "exception_type": type(error).__name__ if error is not None else None,
        "per_object_bytes": _DIAGNOSTIC_FILE_BYTES, "total_bytes": _DIAGNOSTIC_TOTAL_BYTES,
        "files": {},
    }
    try:
        os.makedirs(log_dir, mode=0o700, exist_ok=True)
        directory = tempfile.mkdtemp(prefix="training_diagnostics_", dir=log_dir)
        os.chmod(directory, 0o700)
        record["attempt"] = os.path.basename(directory)

        def write(name: str, data: bytes) -> None:
            space = os.statvfs(log_dir)
            if space.f_bavail * space.f_frsize < len(data) + _DIAGNOSTIC_FREE_BYTES:
                raise OSError(errno.ENOSPC, "insufficient diagnostic space")
            path = os.path.join(directory, name)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            try:
                with os.fdopen(fd, "wb", buffering=0) as stream:
                    os.fchmod(stream.fileno(), 0o600)
                    if stream.write(data) != len(data):
                        raise OSError(errno.EIO, "short diagnostic write")
            except Exception:
                os.unlink(path)
                raise

        # An interruption during collection leaves an explicitly incomplete receipt.
        write("receipt.json", json.dumps(record, separators=(",", ":")).encode("utf-8"))
        remaining = _DIAGNOSTIC_TOTAL_BYTES
        pipes = {"stdout.bin": getattr(proc, "stdout", getattr(error, "output", None)),
                 "stderr.bin": getattr(proc, "stderr", getattr(error, "stderr", None))}
        for name in ("meta.json", "log.jsonl", "stdout.bin", "stderr.bin"):
            entry = {"status": "missing", "source_bytes": None, "retained_bytes": 0,
                     "truncated": False, "offset": None, "region": None, "sha256": None}
            record["files"][name] = entry
            try:
                allowance = min(_DIAGNOSTIC_FILE_BYTES, remaining)
                if name in pipes:
                    data = pipes[name]
                    if data is None:
                        continue
                    if isinstance(data, str):
                        data = data.encode("utf-8", "replace")
                    size = len(data)
                    offset = max(0, size - allowance)
                    data = data[offset:offset + allowance]
                    entry["source_bytes"] = size
                else:
                    path = os.path.join(out_dir, name)
                    if not stat.S_ISREG(os.lstat(path).st_mode):
                        entry["status"] = "not_regular"
                        continue
                    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                    with os.fdopen(fd, "rb", buffering=0) as stream:
                        info = os.fstat(stream.fileno())
                        if not stat.S_ISREG(info.st_mode):
                            entry["status"] = "not_regular"
                            continue
                        size = info.st_size  # Observed size; hashes cover only retained bytes.
                        entry["source_bytes"] = size
                        if name == "meta.json" and size > allowance:
                            entry["status"] = "oversized"
                            continue
                        offset = max(0, size - allowance)
                        stream.seek(offset)
                        data = stream.read(min(size, allowance))
                remaining -= min(size, allowance)
                write(name, data)
                truncated = offset > 0 or len(data) < size
                entry.update(status="truncated" if truncated else "saved",
                             retained_bytes=len(data), truncated=truncated, offset=offset,
                             region="tail" if offset else ("prefix" if truncated else "full"),
                             sha256=hashlib.sha256(data).hexdigest())
            except FileNotFoundError:
                entry["status"] = "missing"
            except Exception as exc:
                entry.update(status="error", error=type(exc).__name__)
        record["complete"] = True
        write("receipt.json.tmp", json.dumps(record, separators=(",", ":")).encode("utf-8"))
        os.replace(os.path.join(directory, "receipt.json.tmp"), os.path.join(directory, "receipt.json"))
    except Exception as exc:  # Diagnostics must never replace the scientific verdict.
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
        # Roll back data if its receipt cannot be committed; try a small private fallback.
        record.update(complete=False, collection_error=type(exc).__name__)
        for entry in record["files"].values():
            if entry["status"] in ("saved", "truncated"):
                entry.update(status="discarded", retained_bytes=0, sha256=None)
        fallback = None
        try:
            data = json.dumps(record, separators=(",", ":")).encode("utf-8")
            space = os.statvfs(log_dir)
            if space.f_bavail * space.f_frsize < len(data) + _DIAGNOSTIC_FREE_BYTES:
                return
            fd, fallback = tempfile.mkstemp(prefix="training_diagnostics_error_", suffix=".json", dir=log_dir)
            with os.fdopen(fd, "wb", buffering=0) as stream:
                os.fchmod(stream.fileno(), 0o600)
                if stream.write(data) != len(data):
                    raise OSError(errno.EIO, "short diagnostic receipt write")
        except Exception:
            if fallback is not None:
                try:
                    os.unlink(fallback)
                except OSError:
                    pass


def _load_candidate_exec():
    """Shared executor (house pattern): netns shim + privilege-dropped sandbox."""
    spec = importlib.util.spec_from_file_location("task_candidate_exec", _CANDIDATE_EXEC)
    if spec is None or spec.loader is None:
        raise OSError(f"candidate executor unavailable at {_CANDIDATE_EXEC}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gpu_count() -> int:
    try:
        import torch
        n = int(torch.cuda.device_count())
        if n > 0:
            return n
    except Exception:  # noqa: BLE001 — fall through to nvidia-smi
        pass
    try:
        proc = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=30)
        if proc.returncode == 0:
            return len([l for l in proc.stdout.decode().splitlines() if l.strip()])
    except (OSError, subprocess.TimeoutExpired):
        pass
    return 0


def resolve_batch(meta_cfg: dict, world: int, seq_len: int = 2048) -> tuple[int, int]:
    """(micro_batch, grad_accum) preserving the frozen global batch
    (GLOBAL_BATCH_TOKENS = 512 seqs x 2048). Honours the submitted split when
    it exactly fits this world size; else derives one; raises when the frozen
    batch cannot be split across `world` ranks."""
    per_step_seqs = scorer.GLOBAL_BATCH_TOKENS // seq_len  # 512
    try:
        mb = int(meta_cfg.get("micro_batch"))
        ga = int(meta_cfg.get("grad_accum"))
        if mb > 0 and ga > 0 and mb * ga * world == per_step_seqs:
            return mb, ga
    except (TypeError, ValueError):
        pass
    mb = 64
    if per_step_seqs % (mb * world) == 0:
        return mb, per_step_seqs // (mb * world)
    if per_step_seqs % world == 0:
        return per_step_seqs // world, 1
    raise RuntimeError(f"cannot split frozen global batch across {world} ranks")


def resolve_design(model_cfg: dict) -> tuple[str, str]:
    """(mlp_spec, mlp_json) from the submission declarations (meta.json
    config.model.mlp / config.model.mlp_hparams), bounded. Defaults reproduce
    the handout configuration ("gelu", {}). Raises on an oversized spec or a
    non-dict / oversized / non-round-trippable hparams payload — the caller
    rejects with `declaration`."""
    spec = str(model_cfg.get("mlp") or "gelu")
    if len(spec) > _MAX_SPEC_CHARS or "\x00" in spec:
        raise RuntimeError("mlp spec oversized")
    hp = model_cfg.get("mlp_hparams", {})
    if hp is None:
        hp = {}
    if not isinstance(hp, dict):
        raise RuntimeError("mlp_hparams not a dict")
    mlp_json = json.dumps(hp)                 # round-trip: sanitizes payload
    if len(mlp_json) > _MAX_HPARAMS_CHARS:
        raise RuntimeError("mlp_hparams oversized")
    return spec, mlp_json


def run_contract(src_dir: str, tests_dir: str, *, mlp: str, mlp_json: str,
                 seed: int, timeout_sec: float = 900.0) -> tuple[bool, str, str]:
    """MLP-block contract probe (pipeline/contract_probe.py) plus the parameter
    ceiling, both on the DECLARED design. Returns (ok, code, detail), code in
    {contract, params, probe_error}; fails closed."""
    py = scorer.scoring_python(src_dir)
    probe = os.path.join(src_dir, "_task_contract_probe.py")
    shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "contract_probe.py"), probe)
    # test.sh uses umask 077. This public probe is created after the source
    # tree's permissions are normalized and must be readable by uid 65534.
    os.chmod(probe, 0o644)
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp",
           "PYTHONPATH": src_dir, "OMP_NUM_THREADS": "4",
           "PYTHONDONTWRITEBYTECODE": "1"}
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    work = tempfile.mkdtemp(prefix="task_mlp_contract_")
    cap = os.path.join(work, "cap.pt")
    verdict = os.path.join(work, "verdict.json")
    os.chmod(work, 0o755)
    common = ["--mlp", mlp, "--mlp-json", mlp_json, "--seed", str(int(seed))]
    try:
        for cmd in ([py, probe, "capture", *common, "--out", cap],
                    [py, probe, "check", *common, "--cap", cap, "--out", verdict]):
            proc = _load_candidate_exec().run(
                cmd, artifact_dir=src_dir, output_dir=work, venv_dir=_VENV_DIR,
                env=env, timeout=timeout_sec)
            if proc.returncode != 0:
                tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-6:]
                print("[contract] probe failed: " + " | ".join(tail), file=sys.stderr)
                return False, "probe_error", f"probe exited {proc.returncode}"
        with open(verdict, encoding="utf-8") as f:
            v = json.load(f)
        if v.get("ok") is not True:
            return False, "contract", f"{v.get('reason', 'violation')}: {v.get('detail', '')}"
        # Early rejection, so an over-budget declared design does not buy a
        # full from-scratch rebuild (~15 GPU-hours) before being zeroed.
        # n_params is reported by the probe inside the CANDIDATE sandbox: this
        # only saves compute on honest submissions and is no security boundary,
        # so a missing or ill-typed value SKIPS the check. The authoritative cap
        # stays check_caps() on the REBUILT run's harness-written meta.json
        # (step_3_scorer, called from verify.py).
        n_params = v.get("n_params")
        detail_parts = [str(v.get("detail", ""))]
        if isinstance(n_params, int) and not isinstance(n_params, bool):
            limit = scorer.param_cap(tests_dir)
            if n_params > limit:
                return False, "params", f"declared design has {n_params} params > {limit}"
            detail_parts.append(f"n_params {n_params} <= {limit}")
        flops_ratio = v.get("mlp_flops_ratio")
        if isinstance(flops_ratio, (int, float)) and not isinstance(flops_ratio, bool):
            flops_limit = scorer.mlp_flops_cap_ratio(tests_dir)
            if flops_ratio > flops_limit:
                return (
                    False,
                    "flops",
                    f"declared design uses {flops_ratio:.4f}x baseline MLP FLOPs > {flops_limit:.2f}x",
                )
            detail_parts.append(f"mlp_flops {flops_ratio:.4f}x <= {flops_limit:.2f}x")
        return True, "", " | ".join(p for p in detail_parts if p)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"[contract] probe error: {exc!r}", file=sys.stderr)
        return False, "probe_error", f"probe raised {type(exc).__name__}"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_training(src_dir: str, out_dir: str, *, mlp: str, mlp_json: str,
                 seed: int, total_tokens: int, wall_sec: float,
                 micro_batch: int, grad_accum: int, nproc: int) -> dict:
    """Returns {ok, reason, train_s}. reason is the fail-closed code:
    train_wall (hard wall exceeded, subprocess timeout) | train_failed."""
    out = {"ok": False, "reason": "", "train_s": 0.0}
    diagnostic_log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
    venv_py = os.path.join(_VENV_DIR, "bin", "python")
    if not os.access(venv_py, os.X_OK):
        print(f"[rebuild] pinned venv python unavailable: {venv_py}", file=sys.stderr)
        out["reason"] = "train_failed"
        if diagnostic_log_dir is not None:
            _retain_training_diagnostics(
                diagnostic_log_dir, src_dir, out_dir, None, out,
                outcome="interpreter_unavailable", timeout=wall_sec)
        return out
    cmd = [venv_py, os.path.join(src_dir, "interface.py"), "--nproc", str(nproc),
           "--mlp", mlp,
           "--mlp-json", mlp_json,
           "--seed", str(int(seed)),
           "--total-tokens", str(int(total_tokens)),
           "--data-dir", "/data/fwedu_train",
           "--dev-bin", "/data/eval_fwedu/dev.bin",
           "--dev-meta", "/data/eval_fwedu/dev_meta.json",
           "--out-dir", out_dir,
           "--micro-batch", str(int(micro_batch)),
           "--grad-accum", str(int(grad_accum)),
           "--compile-full"]
    # Explicit minimal sandbox env — nothing inherited. HOME=/tmp gives
    # torch.compile/triton their writable caches on the jail's private tmpfs.
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "PYTHONPATH": src_dir,
        "OMP_NUM_THREADS": "4",
        "TORCHINDUCTOR_COMPILE_THREADS": "4",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    }
    os.makedirs(out_dir, exist_ok=True)

    proc = error = None
    outcome = "spawn_error"
    t0 = time.time()
    try:
        try:
            candidate_exec = _load_candidate_exec()
            proc = candidate_exec.run(
                cmd,
                artifact_dir=src_dir,
                output_dir=out_dir,
                venv_dir=_VENV_DIR,
                env=env,
                timeout=wall_sec,
                ro_binds=[_TRAIN_DATA_DIR],
                keep_output_names=("meta.json", "log.jsonl"),
            )
        except subprocess.TimeoutExpired as exc:
            error = exc
            outcome = "timeout"
            out["reason"] = "train_wall"
            out["train_s"] = time.time() - t0
            return out
        except (OSError, ValueError, PermissionError) as exc:
            error = exc
            print(f"[rebuild] sandbox start failed: {exc!r}", file=sys.stderr)
            out["reason"] = "train_failed"
            return out
        out["train_s"] = time.time() - t0
        if proc.returncode != 0:
            outcome = "nonzero_exit"
            # Emit a BYTE-bounded tail, not the last N lines: torchrun prints each
            # rank's traceback BEFORE its "Root Cause" banner, so a 10-line tail
            # keeps only the banner and discards every actual exception — the
            # reason an 8-rank failure was undiagnosable from the trial log. 16 KiB
            # covers the whole multi-rank block while staying bounded.
            sys.stderr.write(proc.stderr.decode("utf-8", "replace")[-_STDERR_TAIL_BYTES:])
            sys.stderr.write(f"\n[rebuild] train failed: exit {proc.returncode}\n")
            sys.stderr.flush()
            out["reason"] = "train_failed"
            return out
        if not os.path.isfile(os.path.join(out_dir, "ckpt.pt")):
            outcome = "missing_checkpoint"
            out["reason"] = "train_failed"
            return out
        outcome = "success"
        out["ok"] = True
        return out
    finally:
        if diagnostic_log_dir is not None:
            _retain_training_diagnostics(
                diagnostic_log_dir, src_dir, out_dir, cmd, out, outcome=outcome,
                timeout=wall_sec, proc=proc, error=error)
