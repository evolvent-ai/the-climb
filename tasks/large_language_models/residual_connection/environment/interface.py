"""Fixed executable boundary for source-based training reproduction.

python interface.py --compile-full --out-dir runs/experiment
Reads the editable config.yaml; --config also accepts a legacy JSON declaration.
The grader restores this file and invokes it with the frozen training budget.
Both loop-test and final verification evaluate freshly reproduced checkpoints.

Grading uses full-model compilation, as in the command above. The warm-step
cap is 993.3 ms, 2.1 times the fixed 473 ms starter reference. The mean is
taken over log.jsonl step_ms records with step > 100 in the full training run.

Public evaluation contract
--------------------------
## Evaluation

Predictions must be causal: a hidden state at position `t` may use only tokens
through `t` in its own row. Each row is an independent sequence, and each
prediction RPC begins a new sequence. Within the checked numerical tolerances,
predictions must be independent of other rows' token values and prior RPCs.
Known batch and context shapes may select a causal computation route; outputs
need not be numerically equal across different shapes.

The grader preserves each scored batch's shape and row order. In every full
batch it privately selects four rows: three receive random suffix cuts, and
one anchor keeps its complete input row. All rows outside those four are
replaced from token zero. The temporal prefixes and the anchor's entire
hidden-state row, including its final position, are checked against scored
outputs. Any checked token's relative L2 error above 0.05 under BF16 is rejected.
Scoring and interventions run in separate sandboxes; the intervention worker
never sees a complete original batch or scored hidden states and is replaced
after at most 64 requests. Fresh same-input replay and context-length checks
also run in separate workers.

The parent uses one paired frozen-head call for the three temporal boundary
labels and one private uniform valid target in the anchor. Temporal acceptance
retains the absolute mean signed NLL change (scored minus perturbed) over valid
sampled boundaries, multiplied by the corpus target count and divided by
`ln(2) * n_bytes`; its limit is 0.0005 BPB-equivalent. Padding is excluded.
Cross-row acceptance is separate: for batch size B and L valid anchor targets,
its signed NLL delta is weighted by B*L; the absolute sum over batches divided
by `ln(2) * n_bytes` must also be at most 0.0005. The strata are never pooled.
This estimates sensitivity under the private mixed interventions, rather than
a whole-corpus counterfactual score. Small batches reserve an intact anchor
and a fully changed row when possible; B=2 privately alternates temporal and
cross checks, with the cross weight divided by its 1/2 selection probability;
B=1 has only temporal checks. Coverage and mode counts are recorded.
These finite checks do not prove causality for arbitrary Python implementations.
All checks, checkpoint loading and BPB computation share the 600-second scoring
limit.

- **Dev (open, unlimited):** `/data/eval_fwedu/dev.bin` and the byte counts in
  `/data/eval_fwedu/dev_meta.json`. Training logs dev BPB every 1000 steps;
  evaluate your local checkpoint with `climb.eval_bpb` whenever useful.
- **Hidden test:** `loop-test submit` captures your source and declarations, trains
  from scratch under the fixed budget, and returns coarse BPB feedback. It uses
  the same pipeline as final verification. A call includes a complete 8B-token
  training run; allow the full training budget plus scoring time.
- You have **10 submit calls**. A failed or cancelled call consumes a call.
  `loop-test status` and `loop-test cancel` are free.
- Edit `/app/config.yaml` to declare `topology`, `seed` (must be 1), `micro_batch` and `grad_accum`.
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

TASK_KIND = "residual_connection"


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
    # Eight ranks share 32 CPUs; avoid eight independent 32-worker compiler pools.
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "4"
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
