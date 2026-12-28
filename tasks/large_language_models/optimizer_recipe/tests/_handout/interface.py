"""Fixed executable boundary for source-based training reproduction.

python interface.py --compile-full --out-dir runs/experiment
Reads the editable config.yaml; --config also accepts a legacy JSON declaration.
The grader restores this file and invokes it with the frozen training budget.
Both loop-test and final verification evaluate freshly reproduced checkpoints.

Grading uses full-model compilation (--compile-full); without this flag,
local training compiles individual attention and MLP modules. The warm-step
cap is 805.8 ms, 1.7 times the fixed 474 ms starter reference. The mean is
taken over log.jsonl step_ms records with step > 100 in the full training run.
Additional trainer flags are forwarded; list them with python -m climb.train --help.

Public evaluation contract
--------------------------
## Evaluation

- **Dev (open, unlimited):** `/data/eval_fwedu/dev.bin` and the byte counts in
  `/data/eval_fwedu/dev_meta.json`. Training logs dev BPB every 1000 steps;
  evaluate your local checkpoint with `climb.eval_bpb` whenever useful.
- **Hidden test:** `loop-test submit` captures your source and declarations, trains
  from scratch under the fixed budget, and returns coarse BPB feedback. It uses
  the same pipeline as final verification. A call includes a complete 8B-token
  training run; allow the full training budget plus scoring time.
- You have **10 submit calls**. A failed or cancelled call consumes a call.
  `loop-test status` and `loop-test cancel` are free.
- Edit `/app/config.yaml` to declare `optimizer`, `opt_hparams`, `seed`, `micro_batch` and `grad_accum`.
  `interface.py` and both grading paths read this same file. The global batch,
  model and training budget remain fixed. Historical `submission/meta.json`
  declarations are accepted only when `config.yaml` is absent.
- Keep local checkpoints for dev experiments; submitted checkpoints are not
  used for scoring.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

TASK_KIND = "optimizer_recipe"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--nproc", type=int)
    parser.add_argument("--out-dir", required=True)
    args, flags = parser.parse_known_args()
    if flags and flags[0] == "--":
        flags = flags[1:]
    if (Path(args.out_dir) / "ckpt.pt").exists():
        raise FileExistsError("Use a fresh output directory for training")
    cfg = {}
    config_path = Path(args.config) if args.config else Path(__file__).with_name("config.yaml")
    if config_path.is_file():
        import yaml
        cfg = yaml.safe_load(config_path.read_text())
        if not isinstance(cfg, dict):
            raise ValueError("Training config must be an object")
        cfg = cfg.get("config", cfg)
        if not isinstance(cfg, dict):
            raise ValueError("Training config must be an object")
    declared = []
    for key in ("seed", "micro_batch", "grad_accum"):
        if key in cfg:
            declared += ["--" + key.replace("_", "-"), str(int(cfg[key]))]
    if TASK_KIND == "optimizer_recipe":
        if "optimizer" in cfg:
            declared += ["--optimizer", str(cfg["optimizer"])]
        if "opt_hparams" in cfg:
            declared += ["--opt-json", json.dumps(cfg["opt_hparams"])]
    elif TASK_KIND == "residual_connection" and "topology" in cfg:
        declared += ["--topology", str(cfg["topology"])]
    import torch
    nproc = args.nproc or torch.cuda.device_count()
    if nproc < 1:
        raise RuntimeError("Training requires a visible GPU")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent)
    env.setdefault("OMP_NUM_THREADS", "4")
    # Match maintainer signing and the verifier's fixed memory allocator.
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    if TASK_KIND == "linear_attention" and "fla_tilelang" in cfg:
        backend = str(cfg["fla_tilelang"])
        if backend not in ("0", "1"):
            raise ValueError("fla_tilelang must be 0 or 1")
        env["FLA_TILELANG"] = backend
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={nproc}", "-m", "climb.train",
               *declared, *flags, "--out-dir", args.out_dir]
    subprocess.run(command, env=env, check=True)
    for name in ("ckpt.pt", "meta.json", "log.jsonl"):
        if not (Path(args.out_dir) / name).is_file():
            raise RuntimeError(f"Training did not produce {name}")


if __name__ == "__main__":
    main()
