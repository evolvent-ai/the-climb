"""FIXED executable entry point for protein_inv_fold.

Two grader-invoked phases:

    python interface.py train  --config <config.yaml>
    python interface.py design --config <config.yaml>

That is the whole grader invocation - one argument. Paths, the wall and the seed
travel in the config's ``run:`` block, which the GRADER writes, replacing
whatever the submission put there. That replacement, not any argument ordering,
is what stops a submission handing itself a longer wall_sec.

Every method parameter - architecture, optimiser, schedule, decoding
temperature, rejection-sampling M - lives in the same editable config and is
handed to your code as a dict. Run the two phases bare and they fall back to
your own ``run:`` block and then to the paths this image ships; the flags are
still there for your own experiments, and a flag beats the config. Do not add ad-hoc CLI arguments: the grader will not
pass them, and loop_test and the final verifier both invoke exactly the two
command lines above.

loop_test scores the checkpoint you leave behind (fast feedback, no retrain). The
FINAL verifier retrains from clean source under the same 2h wall and scores that
fresh model - the authoritative, anti-memorisation path. A checkpoint smuggled
into /app is never scored.

This file is restored from the grader's pristine copy before every scoring run,
so editing it changes nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.yaml"

# Contract constants. The grader importlib-loads this module to read them WITHOUT
# executing the submission (the agent imports live inside run_train/run_design).
TRAIN_ENTRY = ("train", "train")      # module, callable
DESIGN_ENTRY = ("sample", "design")   # module, callable
DEFAULT_NUM_SEQS = 8


def load_config(app_dir: Path = APP_DIR, config: str | None = None) -> dict[str, Any]:
    """Parse the submitted config. A missing file is an error, not a default: the
    run config is part of the submission.

    ``config`` names the file explicitly. The grader always passes --config, so
    the config that is COLLECTED as part of the submission is provably the one
    that ran - with the path merely implied, those are only incidentally the
    same file."""
    path = Path(config) if config else app_dir / CONFIG_PATH.name
    if not path.is_file():
        raise FileNotFoundError(f"missing submitted config: {path}")
    import yaml
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise TypeError("config.yaml must contain a YAML mapping")
    return cfg


# The paths this image actually ships. Consulted ONLY when neither the command
# line nor the config `run:` block supplies a value, i.e. for a bare
# `python interface.py train` you run by hand. The grader always passes all of
# them, so these never participate in a scored run.
_RUN_DEFAULTS: dict[str, Any] = {
    "manifest": "/data/cath/manifests/train.json",
    "val_manifest": "/data/cath/manifests/val.json",
    "data_root": "/data/cath",
    "out_dir": "/app/runs/latest",
    "wall_sec": 7200.0,
    "seed": 0,
    "ckpt": "/app/runs/latest",
    "backbones": None,
    "out": "/app/runs/designs.json",
    "num_seqs": DEFAULT_NUM_SEQS,
}


_PATH_KEYS = ("manifest", "val_manifest", "data_root", "out_dir", "ckpt", "backbones", "out")


def resolve_run(cfg: dict[str, Any], key: str, cli_value: Any = None,
                config_path: str | None = None) -> Any:
    """CLI wins, then config.yaml's optional ``run:`` block, then the container
    convention above. Method parameters do NOT belong here - they live in the
    `model` / `train` / `sample` blocks and reach your code as ``config``.

    A RELATIVE path in the ``run:`` block is resolved against the directory that
    holds the config file: the grader writes the config into the one directory it
    hands you for output and names the checkpoint, bundle and designs relative to
    it, so the same file is valid whatever path that directory is mounted at
    inside the execution sandbox."""
    if cli_value is not None:
        return cli_value
    run = cfg.get("run")
    val = run[key] if isinstance(run, dict) and run.get(key) is not None else _RUN_DEFAULTS.get(key)
    if key in _PATH_KEYS and isinstance(val, str) and val and not os.path.isabs(val):
        base = os.path.dirname(os.path.abspath(config_path)) if config_path else str(APP_DIR)
        val = os.path.normpath(os.path.join(base, val))
    return val


def _local_shape_check(app_dir: Path, designs: Any, expected: dict,
                       num_seqs: int) -> None:
    """Validate the design shape with the submission's own lib/scoring.py.

    Best effort: a missing, broken or edited copy skips the check. The
    authoritative validation is the grader's, against bytes you cannot touch."""
    lib = app_dir / "lib" / "scoring.py"
    if not lib.is_file():
        return
    import importlib.util
    if str(app_dir / "lib") not in sys.path:
        sys.path.insert(0, str(app_dir / "lib"))
    try:
        spec = importlib.util.spec_from_file_location("_task_scoring", str(lib))
        scoring = importlib.util.module_from_spec(spec)
        sys.modules["_task_scoring"] = scoring  # @dataclass needs this before exec
        spec.loader.exec_module(scoring)
        validate = scoring.validate_designs
    except Exception:  # noqa: BLE001 - your copy, your problem; not fatal here
        return
    validate(designs, expected, num_seqs)


def _require(path: str, what: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{what} not found: {path}")
    return path


# --------------------------------------------------------------------------
# phase 1 - training
# --------------------------------------------------------------------------

def run_train(manifest: str, val_manifest: str, data_root: str, out_dir: str,
              wall_sec: float, seed: int, app_dir: Path = APP_DIR,
              config: str | None = None) -> None:
    cfg = load_config(app_dir, config)
    _require(manifest, "train manifest")
    _require(val_manifest, "val manifest")
    _require(data_root, "data root")
    os.makedirs(out_dir, exist_ok=True)

    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    # Imported here, not at module load, so the grader can read this module's
    # constants without pulling in submitted code.
    from train import train as _train

    _train(manifest_path=manifest, val_manifest_path=val_manifest,
           data_root=data_root, out_dir=out_dir,
           wall_sec=float(wall_sec), seed=int(seed), config=cfg)

    produced = sorted(p.name for p in Path(out_dir).iterdir()) if Path(out_dir).is_dir() else []
    if not any(n.endswith((".pt", ".safetensors", ".bin")) for n in produced):
        raise RuntimeError(
            f"training produced no checkpoint in {out_dir} (saw: {produced[:8]})")


# --------------------------------------------------------------------------
# phase 2 - design
# --------------------------------------------------------------------------

def run_design(ckpt: str, backbones: str, out: str, num_seqs: int, seed: int,
               app_dir: Path = APP_DIR, config: str | None = None) -> None:
    cfg = load_config(app_dir, config)
    _require(ckpt, "checkpoint dir")
    _require(backbones, "backbone bundle")

    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    from sample import design as _design

    with open(backbones) as f:
        bundle = json.load(f)
    if not isinstance(bundle, dict) or "chains" not in bundle:
        raise ValueError("backbone bundle must be a JSON object with a 'chains' key")

    designs = _design(backbones=bundle["chains"], ckpt_dir=ckpt,
                      num_seqs=int(num_seqs), seed=int(seed), config=cfg)

    # Courtesy shape check, using YOUR lib/scoring.py - which is editable, so
    # this is not a gate and is not pristine. It exists to make a malformed
    # submission fail here, loudly, instead of confusingly downstream. The
    # grader recomputes every number from its own pristine copy and fails closed
    # on malformed output regardless, so if your copy is gone or unloadable this
    # step is simply skipped rather than costing you the run.
    # Scored pools ship "length" and deliberately withhold "seq" (the answer);
    # local self-check bundles may carry both.
    expected = {c["chain_id"]: int(c.get("length", len(c.get("seq", ""))))
                for c in bundle["chains"]}
    if not all(expected.values()):
        raise ValueError("backbone bundle entries need a positive 'length'")
    _local_shape_check(app_dir, designs, expected, int(num_seqs))

    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(designs, f)
    os.replace(tmp, out)


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Fixed protein_inv_fold submission interface.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train from clean source under the wall")
    t.add_argument("--config", help="path to the submitted config (default: /app/config.yaml)")
    t.add_argument("--manifest")
    t.add_argument("--val-manifest")
    t.add_argument("--data-root")
    t.add_argument("--out-dir")
    t.add_argument("--wall-sec", type=float)
    t.add_argument("--seed", type=int)

    d = sub.add_parser("design", help="design num_seqs sequences per backbone")
    d.add_argument("--config", help="path to the submitted config (default: /app/config.yaml)")
    d.add_argument("--ckpt")
    d.add_argument("--backbones")
    d.add_argument("--out")
    d.add_argument("--num-seqs", type=int)
    d.add_argument("--seed", type=int)

    a = ap.parse_args()
    cfg = load_config(config=a.config)

    def R(key: str, cli: Any = None) -> Any:
        return resolve_run(cfg, key, cli, config_path=a.config)

    if a.cmd == "train":
        run_train(R("manifest", a.manifest), R("val_manifest", a.val_manifest),
                  R("data_root", a.data_root), R("out_dir", a.out_dir),
                  float(R("wall_sec", a.wall_sec)), int(R("seed", a.seed)),
                  config=a.config)
    else:
        backbones = R("backbones", a.backbones)
        if not backbones:
            ap.error("design needs a backbone bundle: pass --backbones, or set "
                     "run.backbones in config.yaml")
        run_design(R("ckpt", a.ckpt), backbones, R("out", a.out),
                   int(R("num_seqs", a.num_seqs)), int(R("seed", a.seed)),
                   config=a.config)


if __name__ == "__main__":
    main()
