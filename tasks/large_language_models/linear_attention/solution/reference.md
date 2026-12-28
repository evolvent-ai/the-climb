# Linear attention references

L1 implements [DeltaNet](https://arxiv.org/abs/2406.06484); L2 implements
[Kimi Linear / KDA](https://arxiv.org/abs/2510.26692). Both carry
[ResFormer value residuals](https://arxiv.org/abs/2410.17897). The selected L3
combination is recorded by its `mixer.py` and `recipe.json`; the original
method-adoption record remains in the evidence archive.

Training embeds the upstream [FLAME loop](https://github.com/fla-org/flame/tree/24dea9133e2166da89a563afbdcefb7c55615646),
with [TorchTitan](https://github.com/pytorch/torchtitan/tree/0b44d4c437c424b6bf719661c0eb4283dc4068bc)
and [Flash Linear Attention v0.5.2](https://github.com/fla-org/flash-linear-attention/tree/v0.5.2).
The adapter supplies this task's model, data iterator, optimizer and observation
hooks. The surrounding 135M architecture and experiment recipe stay fixed.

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

Current reference applicability certificates bind each selected method, its
original complete measurement and the qualified installed source and data.
The ladder metadata pins the exact certificate bytes and preserves the
original scores, source identities, signatures and measurement records in
their immutable evidence archive. Whole-task release acceptance remains separate from reference eligibility.

## Horizon (`L4`)

`L4 = 0.86044` (`type: proxy`, Class 6, `gamma = 1.0`) is the released
[SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) checkpoint
(135M backbone and same tokenizer, trained on 2T tokens — 250× the 8B task
budget) scored on the same clean hidden test slice. Two caveats are explicitly
documented: (1) SmolLM2's pretraining mix includes FineWeb-Edu, making this
data-capacity proxy optimistic; and (2) SmolLM2 uses standard quadratic softmax
attention rather than a fixed-state linear mixer, so `L4` serves strictly as an
external Class-6 upper reference rather than a compute- or architecture-matched
bound.
