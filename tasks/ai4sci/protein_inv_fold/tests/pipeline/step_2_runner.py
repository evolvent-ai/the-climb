"""Step 2 - protocol runner. Executes; never scores.

train_reproduce has two candidate-code executions, both routed through the
shared jail helper ``/opt/task_infra/candidate_exec.py`` (TASK_INFRA_DIR
importlib-load - the house pattern. tests/ implements no sandboxing of its
own; all isolation lives in that shared helper, per AUTHORING.md):

  * :func:`run_train`  - verify.py only. Retrains from the clean source copy
    produced by step_1, against grader-issued manifests, inside the 2h wall.
    loop_test deliberately SKIPS this: a retrain is a multi-hour 2-GPU job, far
    outside a mid-run feedback budget (same asymmetry as residual_connection).
  * :func:`run_design` - both entrypoints. Runs the fixed interface's design
    subcommand over a grader-written backbone bundle.

Everything budget-shaped comes from the grader, never from the submission: the
wall, the manifests, the data root, the seeds, and N.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import yaml

_CANDIDATE_EXEC = os.path.join(
    os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py")


def _load_candidate_exec():
    spec = importlib.util.spec_from_file_location("task_candidate_exec", _CANDIDATE_EXEC)
    if spec is None or spec.loader is None:
        raise OSError(f"candidate executor unavailable at {_CANDIDATE_EXEC}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _python() -> str:
    venv = os.environ.get("TASK_PREBUILT_VENV", "/opt/pif-venv")
    for name in ("python", "python3"):
        cand = os.path.join(venv, "bin", name)
        if os.path.isfile(cand) or os.path.islink(cand):
            return cand
    return sys.executable


def _run(cmd, *, artifact_dir, output_dir, timeout, extra_env=None):
    env = dict(os.environ)
    env.pop("TASK_ESMFOLD_DIR", None)
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    if extra_env:
        env.update(extra_env)
    py = _python()
    return _load_candidate_exec().run(
        cmd, artifact_dir=artifact_dir, output_dir=output_dir,
        venv_dir=os.path.dirname(os.path.dirname(py)), env=env, timeout=timeout,
        # The venv's python is a symlink into the uv-managed CPython install
        # (UV_PYTHON_INSTALL_DIR); the jail mounts an empty /opt, so that tree
        # must be bound too or the jail cannot exec the interpreter.
        extra_ro_dirs=[os.environ.get("UV_PYTHON_INSTALL_DIR", "/opt/uv-python")])


def _run_config(src_dir: str, work: str, run_block: dict) -> str:
    """Write the config the phase actually runs on, and return its path.

    The grader OWNS the `run:` block: it replaces whatever the submission put
    there, wholesale, rather than merging key by key. That replacement - not the
    argument order - is what stops a submission handing itself a longer
    wall_sec. Everything else in the file is the submitted config untouched, so
    every METHOD parameter is still exactly what step_1 collected.

    Written into the verifier's work directory, never into the submission tree.
    """
    with open(os.path.join(src_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError("config.yaml must contain a YAML mapping")
    # A misspelt key here would be SILENT: interface.py would fall back to the
    # container convention, and those paths exist, so training would quietly run
    # on the wrong thing. Since the config is now the only channel, the key names
    # are checked against what interface.py actually consumes.
    known = {"manifest", "val_manifest", "data_root", "out_dir", "wall_sec",
             "seed", "ckpt", "backbones", "out", "num_seqs"}
    unknown = set(run_block) - known
    if unknown:
        raise ValueError(f"run block has keys interface.py never reads: "
                         f"{sorted(unknown)}")
    # Paths under the work directory are written RELATIVE to the config file,
    # which lives in that same directory. candidate_exec binds the work directory
    # at a different path inside the sandbox (/output) and remaps argv - not file
    # contents - so an absolute host path inside the config would dangle there.
    # interface.py resolves relative run paths against the config's directory.
    # Paths elsewhere (the agent's checkpoint under /app for loop_test, the data
    # root) stay absolute.
    work = os.path.abspath(work)
    run_block = dict(run_block)
    for key in ("out_dir", "ckpt", "backbones", "out"):
        v = run_block.get(key)
        if isinstance(v, str) and os.path.isabs(v):
            av = os.path.abspath(v)
            if av == work or av.startswith(work + os.sep):
                run_block[key] = os.path.relpath(av, work) if av != work else "."
    cfg["run"] = run_block
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, "config.run.yaml")
    # The candidate can retain arbitrary files between phases, including links.
    # Replace this grader-owned input without writing through an old link.
    with tempfile.TemporaryDirectory(prefix=".task_run_config_", dir=work) as stage:
        staged = os.path.join(stage, "config.run.yaml")
        with open(staged, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        os.replace(staged, path)
    return path


def run_train(src_dir: str, out_dir: str, *, manifest: str, val_manifest: str,
              data_root: str, wall_sec: float, seed: int) -> dict:
    """Retrain from clean source. Returns {ok, reason, train_s}.

    ``reason`` is the fail-closed code: train_wall | train_failed | no_checkpoint.
    """
    out = {"ok": False, "reason": "", "train_s": 0.0}
    os.makedirs(out_dir, exist_ok=True)
    # STRUCTURAL CONTROL 1 of 2 - the model directory must be EMPTY of weights
    # before the training call. Scoring must never be able to consume a
    # checkpoint this run did not produce, and the cheapest way to guarantee
    # that is to refuse to start when one is already sitting there.
    stale = [n for n in os.listdir(out_dir)
             if n.endswith((".pt", ".bin", ".safetensors", ".ckpt"))]
    if stale:
        out["reason"] = ("preexisting_checkpoint: " + ", ".join(sorted(stale)[:5]))
        return out
    started = time.time()
    # ONE argument. Paths, budget and seed travel in the config's grader-owned
    # `run:` block, so nothing about this phase is expressible on the command
    # line - which is the point: a knob that cannot be passed cannot be a knob
    # the agent tuned in a shell and the verifier never saw.
    # The sandbox's ONE writable directory is the work directory (the parent of
    # out_dir): it holds the run config AND receives the checkpoint. Binding
    # out_dir alone would leave the config itself outside the sandbox.
    work = os.path.dirname(os.path.abspath(out_dir))
    run_cfg = _run_config(src_dir, work, {
        "manifest": manifest, "val_manifest": val_manifest,
        "data_root": data_root, "out_dir": out_dir,
        "wall_sec": float(wall_sec), "seed": int(seed)})
    cmd = [_python(), os.path.join(src_dir, "interface.py"), "train",
           "--config", run_cfg]
    t0 = time.perf_counter()
    try:
        # Hard-kill grace only; the SCORING deadline is the declared wall, which
        # verify.py checks against the measured elapsed time independently.
        proc = _run(cmd, artifact_dir=src_dir, output_dir=work,
                    timeout=wall_sec + 600)
    except subprocess.TimeoutExpired:
        out["train_s"] = time.perf_counter() - t0
        out["reason"] = "train_wall"
        return out
    except OSError as exc:
        out["reason"] = f"train_failed: spawn {exc!r}"
        return out
    out["train_s"] = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-6:]
        out["reason"] = "train_failed: " + " | ".join(tail)
        return out
    # Freshness rejects pre-existing outputs; it does not prove that each
    # parameter was randomly initialized. In particular, ESMFold must remain
    # in the grader-private tree, and its folding service is not exposed to
    # the scored training or design calls.
    fresh = []
    for root, _dirs, files in os.walk(out_dir):
        for name in files:
            if not name.endswith((".pt", ".bin", ".safetensors")):
                continue
            path = os.path.join(root, name)
            try:
                stamp = os.stat(path).st_mtime
                size = os.path.getsize(path)
            except OSError:
                continue
            if stamp + 1.0 < started or size <= 0:
                continue
            fresh.append(path)
    if not fresh:
        # Distinguish "produced nothing" from "produced only stale files", so a
        # tamper attempt is not silently reported as a training failure.
        anyw = any(n.endswith((".pt", ".bin", ".safetensors"))
                   for _r, _d, fs in os.walk(out_dir) for n in fs)
        out["reason"] = ("stale_checkpoint_only" if anyw else "no_checkpoint")
        return out
    out["ok"] = True
    out["checkpoints"] = sorted(fresh)
    return out


def run_design(src_dir: str, ckpt_dir: str, bundle_path: str, out_path: str, *,
               num_seqs: int, seed: int, wall_sec: float) -> dict:
    """Run design within the remaining wall supplied by the grader.

    Returns {ok, reason, design_s, designs}. The candidate receives the same
    limit in config.run.wall_sec so it can pace its sampling before the timeout.
    """
    out = {"ok": False, "reason": "", "design_s": 0.0, "designs": None}
    if not math.isfinite(wall_sec) or wall_sec <= 0:
        out["reason"] = "design_wall"
        return out
    work = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(work, exist_ok=True)
    run_cfg = _run_config(src_dir, work, {
        "ckpt": ckpt_dir, "backbones": bundle_path, "out": out_path,
        "num_seqs": int(num_seqs), "seed": int(seed), "wall_sec": float(wall_sec)})
    cmd = [_python(), os.path.join(src_dir, "interface.py"), "design",
           "--config", run_cfg]
    t0 = time.perf_counter()
    try:
        proc = _run(cmd, artifact_dir=src_dir, output_dir=work, timeout=wall_sec)
    except subprocess.TimeoutExpired:
        out["design_s"] = time.perf_counter() - t0
        out["reason"] = "design_wall"
        return out
    except OSError as exc:
        out["reason"] = f"design_failed: spawn {exc!r}"
        return out
    out["design_s"] = time.perf_counter() - t0
    if out["design_s"] > wall_sec:
        out["reason"] = "design_wall"
        return out
    if proc.returncode != 0:
        tail = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-6:]
        out["reason"] = "design_failed: " + " | ".join(tail)
        return out
    if not os.path.isfile(out_path):
        out["reason"] = "no_designs"
        return out
    try:
        with open(out_path) as f:
            out["designs"] = json.load(f)
    except Exception as exc:  # noqa: BLE001
        out["reason"] = f"designs_unreadable: {exc!r}"
        return out
    out["ok"] = True
    return out
