# MLP references

Under the iso-parameter cap (`<= +1.0%`, i.e. `<= 135,860,158` parameters; all
three reference rungs stay within `+0.25%`), the single-pass MLP matmul FLOPs
cap (`<= 1.05x` baseline SwiGLU = `<= 167.22 MFLOPs/token`), and the
`layer_idx`-aware `build_mlp(spec, cfg, layer_idx=i)` contract:

- **L1 (`SwiGLU`)**: retains the three-matrix gated block ([GLU Variants](https://arxiv.org/abs/2002.05202))
  at uniform width `1,536` (`134,515,008` params, `+0.000%`, `1.0000x` MLP
  FLOPs; `0.901315` clean test BPB).
- **L2 (`MoAOne`, `moa_one`)**: single-pass One-sided Type-II
  [Mixture of Activations](https://arxiv.org/abs/2605.26647) (Eq. 8) using the
  complete 7-activation published dictionary (`GELU`, `SiLU`, `ReLU^2`,
  `LeakyReLU(0.01)`, `tanh`, `ReLU`, `Identity`) with a zero-initialized token
  router, standard incoming-row
  [Weight Normalization](https://arxiv.org/abs/1602.07868) on `gate`/`up`/`down`,
  and analytic variance-matched down-projection initialization (`0.39189`)
  (`134,745,408` params, `+0.1713%`, `1.0015x` MLP FLOPs, `1.088x` warm step
  time; `0.897316` clean test BPB, `-0.004000` vs L1).
- **L3 (`DepthRoutedXIELU`, `depth_routed_xielu`, Codex `gpt-6-astra`, 2026-12-20)**:
  strictly single-pass depth-allocated [xIELU](https://arxiv.org/abs/2411.13010)
  FFN adapting the layer-wise width allocation principle of
  [OpenELM](https://arxiv.org/abs/2404.14619) (power profile spanning widths
  `280..6144` across `L0..29`, `width_multiple=8`, variance-matched
  down-projection init `sqrt(2304/w_l)`), combined with per-unit
  [Weight Normalization](https://arxiv.org/abs/1602.07868), per-channel xIELU
  with centered activation shift and bounded 1-D per-unit sharpness, a
  zero-initialized rank-8 token-conditioned input gate (`2*sigmoid`), and
  zero-initialized 1-D per-channel residual damping (`134,826,672` params,
  `+0.2317%`, `0.9985x` MLP FLOPs, `1.235x` warm step time; `0.894849` clean
  test BPB, `-0.002466` vs L2 and `-0.006466` vs L1).

## Horizon (`L4`)

`L4 = 0.860436` (`0.8604355778293966`, `type: proxy`, Class 6, `gamma = 1.0`)
is the released [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
checkpoint (identical 135M architecture and tokenizer, trained on 2T tokens —
250x the 8B task budget) scored on the same clean hidden test slice. Because
SmolLM2's pretraining mix includes FineWeb-Edu, this empirical data-capacity
proxy is documented as an optimistic upper reference rather than a
compute-matched bound.

Each reference bundle under `solution/L{1,2,3}/` is self-contained and exports
`build_mlp(spec, cfg, layer_idx=0)`. Published components receive their existing
attribution.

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

The precomputed ladder metadata links each selected value to its measured clean
content-isolated hidden-test receipt (`0e73586061f3c420f8969dc378d0705546ea487edce04d5b5e54a2dbfabebd7d`,
`content_isolation_sha256: 0591ac66bc2419cc469bb4d1bc5efa5595d481bd751aa8e11604fd223a03a270`).
The current trainer disables Dynamo's DDP graph partitioning.
