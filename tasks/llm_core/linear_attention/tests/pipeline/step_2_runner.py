"""Frozen training invocation through interface.py and the shared candidate executor.
Shared by loop-test and final verification.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import time

from . import step_3_scorer as scorer

_VENV_DIR = os.environ.get("TASK_PREBUILT_VENV", "/opt/linattn-venv")
_CANDIDATE_EXEC = os.path.join(
    os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py")
_FAILURE_FILE_BYTES = 1024 * 1024


def _retain_training_failure(src_dir: str, out_dir: str, cmd: list[str],
                             result: dict, *, failure: str, timeout: float,
                             returncode: int | None = None,
                             stdout: bytes | str | None = None,
                             stderr: bytes | str | None = None,
                             error: Exception | None = None) -> None:
    """Best-effort private diagnostics, after timing and before rebuild cleanup."""
    try:
        log_dir = os.environ.get("LOG_DIR", "/logs/verifier")
        os.makedirs(log_dir, mode=0o700, exist_ok=True)
        directory = tempfile.mkdtemp(prefix="train_failure_", dir=log_dir)

        def write(name: str, data: bytes) -> None:
            fd = os.open(os.path.join(directory, name),
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)

        def retain(name: str, data: bytes | str | None, size: int | None = None) -> dict:
            if data is None:
                return {"state": "missing", "source_bytes": None,
                        "retained_bytes": 0, "truncated": False}
            if isinstance(data, str):
                data = data.encode("utf-8", "replace")
            size = len(data) if size is None else size
            tail = data[-_FAILURE_FILE_BYTES:]
            write(name, tail)
            return {"state": "saved", "source_bytes": size,
                    "retained_bytes": len(tail), "truncated": size > len(tail),
                    "retention": "tail"}

        files = {"stdout.bin": retain("stdout.bin", stdout),
                 "stderr.bin": retain("stderr.bin", stderr)}
        # Only these two candidate-written files are eligible. Never follow a
        # link or block on a FIFO, including a replacement between stat/open.
        for name in ("meta.json", "log.jsonl"):
            path = os.path.join(out_dir, name)
            try:
                if not stat.S_ISREG(os.lstat(path).st_mode):
                    files[name] = {"state": "not_regular"}
                    continue
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode):
                        files[name] = {"state": "not_regular"}
                        continue
                    stream.seek(max(0, info.st_size - _FAILURE_FILE_BYTES))
                    files[name] = retain(name, stream.read(_FAILURE_FILE_BYTES), info.st_size)
            except FileNotFoundError:
                files[name] = retain(name, None)
            except OSError as exc:
                files[name] = {"state": "io_error", "errno": exc.errno}

        with open(__file__, "rb") as stream:
            runner_sha256 = hashlib.sha256(stream.read()).hexdigest()
        receipt = {
            "schema_version": 1,
            "source": {"task": "linear_attention", "runner": os.path.abspath(__file__),
                       "runner_sha256": runner_sha256, "candidate_executor": _CANDIDATE_EXEC,
                       "src_dir": src_dir, "out_dir": out_dir},
            "failure": failure, "result": dict(result), "returncode": returncode,
            "requested_command": cmd, "requested_timeout_sec": timeout,
            "error": ({"type": type(error).__name__, "message": str(error)[:4096]}
                      if error is not None else None),
            "file_byte_limit": _FAILURE_FILE_BYTES, "files": files,
        }
        write("receipt.json", json.dumps(receipt, indent=2).encode("utf-8"))
    except Exception:  # Diagnostics must never replace the original verdict.
        pass


def _load_candidate_exec():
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
    mb = 32
    if per_step_seqs % (mb * world) == 0:
        return mb, per_step_seqs // (mb * world)
    if per_step_seqs % world == 0:
        return per_step_seqs // world, 1
    raise RuntimeError(f"cannot split frozen global batch across {world} ranks")


def resolve_tilelang(meta_cfg: dict) -> str:
    """The one env declaration a submission may make: FLA_TILELANG in
    {"0", "1"} (default "0" — the backend the reference rungs were signed
    under). Invalid declarations fail closed."""
    v = str(meta_cfg.get("fla_tilelang", "0")).strip()
    if v not in ("0", "1"):
        raise ValueError("fla_tilelang must be 0 or 1")
    return v


def run_training(src_dir: str, out_dir: str, *, seed: int,
                 total_tokens: int, wall_sec: float,
                 micro_batch: int, grad_accum: int, nproc: int,
                 fla_tilelang: str = "0", compile_mixers: bool = False) -> dict:
    """Returns {ok, reason, train_s}. reason is the fail-closed code:
    train_wall (hard wall exceeded, subprocess timeout) | train_failed."""
    out = {"ok": False, "reason": "", "train_s": 0.0}
    py = os.path.join(_VENV_DIR, "bin", "python")
    if not os.access(py, os.X_OK):
        print(f"[rebuild] pinned venv python unavailable: {py}", file=sys.stderr)
        out["reason"] = "train_failed"
        return out
    cmd = [py, os.path.join(src_dir, "interface.py"), "--nproc", str(nproc),
           "--seed", str(int(seed)),
           "--total-tokens", str(int(total_tokens)),
           "--data-dir", "/data/fwedu_train",
           "--dev-bin", "/data/eval_fwedu/dev.bin",
           "--dev-meta", "/data/eval_fwedu/dev_meta.json",
           "--out-dir", out_dir,
           "--micro-batch", str(int(micro_batch)),
           "--grad-accum", str(int(grad_accum))]
    if compile_mixers:
        cmd += ["--compile-mixers"]
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "PYTHONPATH": src_dir,
        "OMP_NUM_THREADS": "4",
        "FLA_TILELANG": fla_tilelang,
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONFAULTHANDLER": "1",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    }
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    try:
        proc = _load_candidate_exec().run(
            cmd, artifact_dir=src_dir, output_dir=out_dir,
            venv_dir=_VENV_DIR, env=env, timeout=wall_sec,
            ro_binds=["/data"], keep_output_names=["meta.json", "log.jsonl"],
            models_dir=None, private_shm=True)
    except subprocess.TimeoutExpired as exc:
        out["reason"] = "train_wall"
        out["train_s"] = time.time() - t0
        _retain_training_failure(src_dir, out_dir, cmd, out, failure="timeout",
                                 timeout=wall_sec, stdout=exc.output, stderr=exc.stderr,
                                 error=exc)
        return out
    except (OSError, ValueError) as exc:
        print(f"[rebuild] spawn failed: {exc!r}", file=sys.stderr)
        out["reason"] = "train_failed"
        _retain_training_failure(src_dir, out_dir, cmd, out, failure="spawn_error",
                                 timeout=wall_sec, error=exc)
        return out
    out["train_s"] = time.time() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr.decode("utf-8", "replace")[-16000:])
        print(f"\n[rebuild] train failed: exit {proc.returncode}", file=sys.stderr)
        out["reason"] = "train_failed"
        _retain_training_failure(src_dir, out_dir, cmd, out, failure="nonzero_exit",
                                 timeout=wall_sec, returncode=proc.returncode,
                                 stdout=proc.stdout, stderr=proc.stderr)
        return out
    if not os.path.isfile(os.path.join(out_dir, "ckpt.pt")):
        out["reason"] = "train_failed"
        _retain_training_failure(src_dir, out_dir, cmd, out, failure="missing_checkpoint",
                                 timeout=wall_sec, returncode=proc.returncode,
                                 stdout=proc.stdout, stderr=proc.stderr)
        return out
    out["ok"] = True
    return out
