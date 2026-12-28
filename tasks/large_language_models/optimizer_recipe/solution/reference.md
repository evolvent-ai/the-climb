# Optimizer recipe references

L1 is the fixed AdamW comparator. L2 follows
[Moonlight Muon](https://arxiv.org/abs/2502.16982) and
[the official Muon implementation](https://github.com/KellerJordan/Muon).
L3 combines the update geometry of [Newton-Muon](https://arxiv.org/abs/2604.01472)
with components attributed to [Scion](https://arxiv.org/abs/2502.07529).
The selected executable source and declaration define the exact composition.
The preserved original reference document records the method-selection audit.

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

The precomputed ladder metadata links each selected value to an immutable
certificate of its applicability to the current source and evaluator. Each
certificate preserves the original measured source, signature definition and
evidence. The task uses a single-seed (`seed=1`) evaluation protocol (`L2 = 0.88751`
calibrated at `seed=1`; `L1 = 0.90054` and `L3 = 0.881625` retain their clean-slice
historical two-seed means, with `sigma_seed ~ 0.00023-0.0004 << tie_tolerance = 0.002`).
The task configuration controls release readiness.

## Horizon (`L4`)

`L4 = 0.86044` (`type: proxy`, Class 6, `gamma = 1.0`) is the released
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) checkpoint
(identical 135M architecture and tokenizer, trained on 2T tokens — 250× the 8B
task budget) scored on the same clean hidden test slice. Because SmolLM2's
pretraining mix includes FineWeb-Edu, this empirical data-capacity proxy is
intentionally documented as an optimistic upper reference rather than a
compute-matched bound.
