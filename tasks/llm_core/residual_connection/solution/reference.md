# Residual connection references

The selected references follow [mHC](https://arxiv.org/abs/2512.24880) and
[Attention Residuals](https://github.com/MoonshotAI/Attention-Residuals).
L2 uses full Attention Residuals; the source and recipe of each selected rung
define its exact layer aggregation, routing and initialization. The scientific
mHC/LHC names remain unchanged. The original attribution and selection audit
are retained with their measured source identities in the evidence archive.

Training uses the pinned [Hugging Face Nanotron source](https://github.com/huggingface/nanotron/tree/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a).
The task adapter preserves the model, optimizer, batching and token accounting;
Nanotron owns the training schedule and data-parallel synchronization.

`environment/upstream/` holds immutable upstream gitlinks.
`environment/build/upstreams.json` selects source inputs, local patches and
expected installed hashes. Image construction reconstructs `/app/vendor/` and
its protected restore copy from those pins; an empty task-only checkout fetches
the exact Git commit. Licenses, patches and installed-source manifests remain
with the reconstructed packages.

`solution/solve.sh` installs the L3 reference solution. The fixed public
interface and task configuration define the scientific experiment. Model
architecture names describe the actual architecture; the SmolLM tokenizer's
upstream model name does not change the 135M architecture.

L1 and L2 are precomputed maintainer quality references originally measured
under extended wall-clock allowances (36,000s train / 1,200s offline eval) when
initial submission caps were 7,200s train, 1.35x warm step time and 600s eval.
Current live submission limits are 10,800 seconds for training, 2.1 times the
baseline warm step time, 900 seconds for scoring, and +3.0% parameter budget.

For L2 maintainer training replay, copy `solution/L2/topology.py` to
`/app/climb/topology.py`, then invoke the fixed interface in the task image:

```sh
timeout 36000 /opt/resconn-venv/bin/python /app/interface.py \
  --config /path/to/task/solution/L2/recipe.json \
  --nproc 8 --compile-full --micro-batch 16 --grad-accum 4 \
  --out-dir /app/runs/l2-replay
```

The preserved JSON recipe is the original 64×1 source declaration; the L2
measurement profile in `tests/ladder/l2/meta.yaml` is 16×4. `interface.py`
loads the recipe first and forwards explicit trainer flags after it, so the
command selects the measured 16×4 batching. Use a fresh output directory and
the maintainer measurement allowances above.

Current reference applicability certificates bind each selected method, its
original complete measurement and the qualified installed source and data.
The ladder metadata pins the exact certificate bytes and preserves the
original scores, source identities, signatures and measurement records in
their immutable evidence archive. Whole-task release acceptance remains separate from reference eligibility.

## Horizon (`L4`)

`L4 = 0.86044` (`type: proxy`, Class 6, `gamma = 1.0`) is the released
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) checkpoint
(identical 135M architecture and tokenizer, trained on 2T tokens — 250× the 8B
task budget) scored on the same clean hidden test slice. Because SmolLM2's
pretraining mix includes FineWeb-Edu, this empirical data-capacity proxy is
documented as an optimistic upper reference rather than a compute-matched bound.
