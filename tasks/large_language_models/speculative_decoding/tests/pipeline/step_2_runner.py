"""Step 2 — Design-B rebuild: retrain the submitted draft_algo package from
scratch under the frozen recipe (verify.py only; loop-test scores the submitted
checkpoint and skips this multi-hour step).

Shared candidate executor: `python -m deepspec.train --package draft_algo --out-dir
<rebuild> --seed <seed>` from the source-only copy of step_1. Everything
recipe-shaped comes from the frozen deepspec/recipe.py (restored pristine);
the submission contributes only its package and one bounded declaration, the
seed (default 1, the rung-signing seed).
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import time

from . import step_3_scorer as scorer


def gpu_count() -> int:
    try:
        import torch
        n = int(torch.cuda.device_count())
        if n > 0:
            return n
    except Exception:  # noqa: BLE001
        pass
    try:
        proc = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=30)
        if proc.returncode == 0:
            return len([l for l in proc.stdout.decode().splitlines() if l.strip()])
    except (OSError, subprocess.TimeoutExpired):
        pass
    return 0


def resolve_seed(meta_cfg: dict) -> int:
    try:
        s = int(meta_cfg.get("seed", 1))
        return s if 0 <= s < 2**31 else 1
    except (TypeError, ValueError):
        return 1


def normalize_checkpoint_link(out_dir: str) -> None:
    """Translate the trainer's absolute /output link after jail copy-back."""
    latest = Path(out_dir)/'ckpt/step_latest'
    if not latest.is_symlink():
        return
    target = os.readlink(latest)
    match = re.fullmatch(r'/output/ckpt/(step_[0-9]+)', target)
    if match is None:
        raise ValueError(f'unexpected checkpoint link: {target!r}')
    checkpoint = latest.parent/match.group(1)
    if checkpoint.is_symlink() or not checkpoint.is_dir():
        raise ValueError('checkpoint link has no local checkpoint directory')
    temporary = latest.with_name('step_latest.restored')
    temporary.symlink_to(match.group(1))
    temporary.replace(latest)


def run_training(src_dir: str, out_dir: str, *, seed: int, wall_sec: float) -> dict:
    """Returns {ok, reason, train_s}; reason = train_wall | train_failed."""
    out = {"ok": False, "reason": "", "train_s": 0.0}
    py = scorer.scoring_python(src_dir)
    cmd = [py, '-I', str(Path(__file__).with_name('isolated_train.py')),
           '--source', src_dir, '--out-dir', out_dir, '--seed', str(int(seed)),
           '--wall-sec', str(float(wall_sec))]
    env = scorer.subproc_env(str(Path(__file__).resolve().parents[1] / '_handout'))
    env["HOME"] = "/tmp"
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(Path(__file__).parent), env=env,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=wall_sec + 30)
        Path(out_dir, 'supervisor.stdout.log').write_bytes(proc.stdout)
        Path(out_dir, 'supervisor.stderr.log').write_bytes(proc.stderr)
    except subprocess.TimeoutExpired:
        out["reason"] = "train_wall"
        out["train_s"] = time.time() - t0
        return out
    except OSError as exc:
        print(f"[rebuild] spawn failed: {exc!r}", file=sys.stderr)
        out["reason"] = "train_failed"
        return out
    out["train_s"] = time.time() - t0
    if proc.returncode == 124:
        out['reason'] = 'train_wall'
        return out
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-12:]
        print("[rebuild] train failed: " + " | ".join(tail), file=sys.stderr)
        out["reason"] = "train_failed"
        return out
    normalize_checkpoint_link(out_dir)
    if scorer.find_ckpt(out_dir) is None or not os.path.isfile(os.path.join(out_dir, "meta.json")):
        out["reason"] = "train_failed"
        return out
    out["ok"] = True
    return out
