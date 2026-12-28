"""speculative_decoding — convenience entry over the FROZEN harness.

    python interface.py train --out-dir runs/<name> [--seed 1] [--max-steps N]
    python interface.py eval  --ckpt runs/<name>/ckpt/step_latest [--prompts-dir eval_prompts/dev] --out-json tau.json

Both subcommands exec the frozen modules (`python -m deepspec.train` /
`python -m deepspec.evaluate`) with `draft_algo` as the package. Editing this
wrapper changes nothing the grader honours: loop-test scores your submitted
checkpoint through the frozen evaluator, and the final verifier retrains your
package by invoking the frozen trainer from restored pristine sources. The one
scoring surface is /app/draft_algo/.

Public evaluation contract
--------------------------
**The proposal contract.** `propose` is called once per round with a
`sampler`. Every draft token must be obtained as `sampler.draw(q)` where `q`
is a full-vocabulary probability distribution for the *next* draft position;
you return the tokens you were given, in order (`verify_input_ids` = current
token + drafted tokens). The harness draws the tokens with its own RNG, keeps
a ledger of `(q, token)` pairs, and verifies **against the ledger** — nothing
you report about probabilities is used. Shaping `q` (calibration, sharpening,
per-position temperature, a correction conditioned on earlier draft tokens)
is legitimate design: whatever you hand to `draw` is what gets verified, so
drafting stays lossless by construction. Autoregressive (one draw per step),
parallel (all positions from one forward), and semi-autoregressive drafters
all fit this contract; see the three reference `draft_ops.py` files.

## Hard limits (enforced; violations return a rejection code, no score)

- `frozen_hash`: any frozen file modified.
- `params`: **trainable** draft parameters > 170,000,000 (the frozen
  embed/lm_head copies do not count; the references use 25M–165M). The inference
  checkpoint also has a 170,000,000-element and 340,000,000-byte budget for
  **all other tensors**, including frozen parameters, buffers, and auxiliary
  weights. Floating weights must be BF16, FP16, or FP32 and are normalized to
  BF16, matching inference precision; integer/bool buffers retain their dtype
  and consume their actual bytes. Only `embed_tokens.weight` and
  `lm_head.weight`, verified exactly against the target, are exempt. Config JSON
  is limited to 65,536 bytes. Metadata and unused training artifacts are omitted
  from the inference checkpoint.
- `budget`: the run did not complete the full frozen schedule (1255 steps,
  512 x 251 samples/epoch) on `/data/train/corpus_130k_filtered.jsonl`.
- `step_time`: median warm training step > 1.6x the starter's reference on
  this hardware (the references measure 0.9x–1.4x).
- `shape_contract`: a proposal whose tokens are not the harness's draws, or
  more than 7 draws in a round, or a `q` that is not a distribution, or a
  violation of the per-round active weight read budget. During evaluation,
  `init_context` may read at most 200,000,000 non-exempt parameter/buffer
  elements, and each verification round (`propose` + `update`) may read at
  most 380,000,000 non-exempt elements (excluding only the frozen target
  `embed_tokens.weight` and `lm_head.weight`; sparse embedding/index lookups
  count only the indexed rows). This blocks brute-force deep autoregressive
  draft loops (e.g., 4-10 layer x 7-step AR reading 440M-1.2B elements/round)
  while preserving pure `tau_macro` scoring for fast parallel, lightweight
  recurrent, and small-AR drafters.
- `eval_wall`: the hidden-split evaluation exceeds 45 min on the available GPUs.

Per-round draft cost (propose wall / verify wall) is recorded in your results
as a diagnostic; keep it in mind — a drafter that costs more than the target
is not useful even at high tau.

Using the target decoder as an auxiliary draft, including carrying its weights
in frozen modules, buffers, encoded payloads, or generated artifacts, violates
the small-draft method boundary. The trusted checks count serialized tensors;
they are not a general proof about every computation in arbitrary Python.
"""
from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "eval"):
        print(__doc__)
        return 2
    mode, rest = sys.argv[1], sys.argv[2:]
    module = "deepspec.train" if mode == "train" else "deepspec.evaluate"
    if mode == "eval" and "--prompts-dir" not in rest:
        rest = ["--prompts-dir", os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_prompts", "dev")] + rest
    cmd = [sys.executable, "-m", module, "--package", "draft_algo", *rest]
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", os.path.dirname(os.path.abspath(__file__)))
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    print("[interface] " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=os.path.dirname(os.path.abspath(__file__)), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
