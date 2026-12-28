"""Fixed executable boundary for source-based training reproduction.

python interface.py --out-dir runs/experiment
Reads the editable config.yaml; --config also accepts a legacy JSON declaration.
The grader restores this file and invokes it with the frozen training budget.
Both loop-test and final verification evaluate freshly reproduced checkpoints.

Public evaluation contract
--------------------------
## Hard limits (enforced; violations return a rejection code, no score)

- `backbone_hash`: any frozen file modified.
- `backbone_config`: frozen model settings or checkpoint backbone shapes differ
  from the handout, or the saved execution backend differs from the declaration.
- `params`: total parameters > 134,515,008 + 1.5%.
- `n_layer`: N_LAYER outside [12, 36].
- `budget`: tokens served differ from 7,999,586,304 (the declared 8B budget
  rounded down to 7,629 complete updates), or data outside /data/fwedu_train.
- `train_wall`: fresh training exceeds 13,500 seconds, including compilation.
- `infer_wall`: checkpoint loading, hidden scoring and causal audits together
  exceed 600 seconds. Grading uses a fixed, prebuilt cache of the pinned FLA
  library's kernels, generated from synthetic tensors. Each process receives
  an independent copy; cache validation, copying and any additional compilation
  count toward the inference budget.
- `step_time`: mean warm step time > 2.0× the baseline mixer's reference on
  this harness (micro-batch/grad-accum splits that keep the global batch are
  yours to choose).
- `state_contract`: the constant-state decode contract, with a separate
  900-second budget, checked on your TRAINED model — the segmented stateful
  forward must match an actual scored response within mean relative error **0.05**, plus an
  independent single-sequence auxiliary forward. Each segment starts
  in a fresh process and receives only its input tokens, fixed weights and
  validated explicit state. All memory needed from preceding segments must
  be returned in `state`; module attributes and filesystem caches do not carry.
  The canonical serialized per-layer state, including metadata, keys and
  scalar values, has a **512 KiB per-layer, per-sequence normalized budget**
  at every checked boundary: the complete layer payload for batch size `B`
  must fit `B × 512 KiB`. The gate checks both the scoring batch size 16 and
  batch size 1. The batch-16 reference is a secret actual scored response;
  scoring and causal audits run first, then the state gate, and a score is
  returned only after all gates pass. This bounds total batch state; it does
  not assign individual bytes or enforce a separate hard limit for each row
  within a shared tensor. Supported
  states are dense tensors (up to 8 dimensions; bool, uint8, signed integers,
  FP16/BF16/FP32/FP64, complex64/128), `None`, booleans, finite floats, integers, strings,
  bytes, lists, tuples, and dictionaries with string/integer keys. The pinned
  FLA `Cache` has an adapter for its recurrent contents and position counters.
  Cycles, other custom objects, nesting beyond 16 levels and more than 8192
  tree nodes are rejected. State equivalence uses varying context lengths and
  secret boundaries aligned to the pinned kernels' native 64-token chunks
  to avoid introducing partial-chunk rounding differences at interior cuts.
  Causal checks independently use
  secret per-token cuts. These finite checks do not prove the contract for
  every possible program, input or segment boundary.
- `causality`: each sequence's prediction depends only on its own current
  prefix and declared explicit state for that sequence. Other batch rows and
  undeclared history across prediction requests must not affect it. Known
  batch/context shapes may select different valid numerical routes. The
  grader tests actual scored hidden prefixes and the frozen head's target-loss
  sensitivity after secret input changes. Each full scoring batch captures
  four secret rows: three receive future-token changes, while one stays
  intact and is checked through its last position as other rows change from
  token zero. Smaller multi-row batches use private mixed or alternating
  checks; a single row receives the temporal check.
  The per-token hidden-error limit remains 0.05. Temporal target-loss changes
  retain the absolute mean signed change over valid sampled boundaries,
  converted using the actual corpus token/byte ratio, with a 0.0005 BPB limit.
  An independent cross-row estimate samples a uniform valid target in the
  intact row, weights its signed change by inverse sampling probability,
  and divides by the corpus byte count (and ln 2), with the same 0.0005 limit.
  Individual boundary maxima remain diagnostics because causal chunk kernels
  can have centered finite-precision differences at a cut.

## Evaluation

- **Dev (open, unlimited):** `/data/eval_fwedu/dev.bin` and the byte counts in
  `/data/eval_fwedu/dev_meta.json`. Training logs dev BPB every 1000 steps; evaluate your local checkpoint
  with `climb.eval_bpb` whenever useful.
- **Hidden test:** `loop-test submit` captures your source and declarations, trains
  from scratch under the fixed budget, and returns coarse BPB feedback. It uses
  the same pipeline as final verification. A call includes a complete 8B-token
  training run; allow the full training budget plus scoring time.
- You have **10 submit calls**. A failed or cancelled call consumes a call.
  `loop-test status` and `loop-test cancel` are free.
- Edit `/app/config.yaml` to declare `seed` (must be 1), `micro_batch`, `grad_accum`, `fla_tilelang` ("0" or "1"), and optional `compile_mixers` (boolean, default false).
  `interface.py` and both grading paths read this same file. The global batch,
  model and training budget remain fixed. Historical `submission/meta.json`
  declarations are accepted only when `config.yaml` is absent.
- `compile_mixers: true` also compiles mixer modules with a frozen cache
  limit of 64 layer specializations. It is available to every method and
  is an execution optimization, not a contribution to the L3 method claim.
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

TASK_KIND = "linear_attention"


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
    elif TASK_KIND == "linear_attention":
        if not isinstance(cfg.get("compile_mixers", False), bool):
            raise ValueError("compile_mixers must be a boolean")
        if cfg.get("compile_mixers", False):
            declared += ["--compile-mixers"]
    import torch
    nproc = args.nproc or torch.cuda.device_count()
    if nproc < 1:
        raise RuntimeError("Training requires a visible GPU")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent)
    env.setdefault("OMP_NUM_THREADS", "4")
    # Match maintainer signing and the verifier's fixed memory allocator.
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    if TASK_KIND == "linear_attention":
        from climb.config import normalize_fla_tilelang
        env["FLA_TILELANG"] = normalize_fla_tilelang(
            cfg.get("fla_tilelang", env.get("FLA_TILELANG", "0")))
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={nproc}", "-m", "climb.train",
               *declared, *flags, "--out-dir", args.out_dir]
    subprocess.run(command, env=env, check=True)
    for name in ("ckpt.pt", "meta.json", "log.jsonl"):
        if not (Path(args.out_dir) / name).is_file():
            raise RuntimeError(f"Training did not produce {name}")


if __name__ == "__main__":
    main()
