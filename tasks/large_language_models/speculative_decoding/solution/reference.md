# Speculative decoding references

The task adapter is based on [DeepSpec](https://github.com/deepseek-ai/DeepSpec/tree/005e03b81cec38b7da6399833d609ee89a2587f2).
Its DFlash2 convolution component follows [z-lab/dflash](https://github.com/z-lab/dflash/tree/07ebd93db9f472af339b644bb70221ad8428328a).
The corresponding upstream licenses and notices ship in `environment/licenses/`.

L1 follows [DFlash](https://arxiv.org/abs/2602.06036); L2 follows
[DSpark](https://arxiv.org/abs/2607.05147). L3 (`causal_ar_4l_sepkv_anchor_tau`,
selected 2026-12-06 under the 380M active-weight-read contract) is a
4-layer causal autoregressive context-cross-attention drafter (`I=2048`) with
dual early/late target-tap projections, dedicated per-layer target K/V
projections, Eagle3-style slot-0 anchor context fusion, learned per-position
temperature calibration, and an exact `0.10 Soft-CE + 0.65 L1 + 0.25 DirectTauGap`
distillation objective (71.3M trainable params, 373.4M active reads/round,
1.187x starter step time). Each package includes its own model, objective,
proposal operations and recipe configuration. The preserved upstream manifest
records exact source mappings and local adaptations.

`solution/solve.sh` installs the selected L1, L2 or L3 recipe. The fixed public
interface, frozen Qwen3-0.6B target model, and task configuration define the
scientific experiment.

All three rungs are unified on single-seed (`seed=1`) full-580 hidden-split
measurements under the current positive ledger-q and residual-mass arithmetic:
- **L1 (`dflash_block7`)**: `2.995749381682912` (`4xH200` validated `seed=1`
  checkpoint; historical 3-seed arithmetic mean `2.969581`).
- **L2 (`dspark_calibrated_block7`)**: `3.5579311473189827` (`4xH200` validated
  `seed=1` checkpoint; historical 3-seed arithmetic mean `3.529951`).
- **L3 (`causal_ar_4l_sepkv_anchor_tau`, Antigravity, 2026-12-06)**:
  `4.022369609301355` (dev `4.027751834898347`), active-read-compliant (`71.3M`
  trainable params, `373.4M` active reads/round, `1.187x` starter step time),
  beating the prior recurrent TreeFlash L3 (`3.797219`) by `+0.2252` (`+4.02`
  tie tolerances).
- **L4 (`lossless_chain_ceiling_gamma_plus_1`, Class-1 `theoretical_bound`,
  `gamma = 1.0`)**: `8.0` (`tau_max = gamma_draft + 1 = 7 + 1`), the exact
  mathematical upper bound for chain speculative decoding under lossless
  rejection sampling, attained if and only if the drafter matches the target
  distribution identically on every slot.

The task's existing release flags govern runtime activation.
