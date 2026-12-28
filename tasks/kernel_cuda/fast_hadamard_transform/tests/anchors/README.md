# FHT grader-only human anchors

The task image builds these two upstreams at immutable commits and installs each
one's wheels into its own directory below `/opt/task_grader/vendor` — `dao/` and
`hadacore/` — which the agent wall masks.  The grader binds exactly the
directories a leg's own solutions need read-only into that leg's jail, at the
same path (`tests/pipeline/step_2_runner.py`, `VENDOR`); the wrappers below
import from there (`TASK_FHT_VENDOR` is unset, so their default path applies):

- Dao-AILab `fast-hadamard-transform` at
  `e7706faf8d1c3b9f241e36860640ad1dac644ede` (BSD-3-Clause): L1 for all seven
  dimensions. `dao-sm100-only.patch` changes only CUDA gencode to
  `compute_100,sm_100`; no kernel source, launch configuration, or arithmetic is
  changed.
- Meta/IBM HadaCore from `meta-pytorch/applied-ai` at
  `2391954b19988bd76cf3c2ea84c1ce74b68d568b` (LICENSE copied from upstream):
  L2 for all seven dimensions. `hadacore-b200.patch` targets `sm_100a`, adds
  B200 SM100 occupancy-tuned XOR-swizzled tensor-core BF16 kernels for
  power-of-two dimensions `d >= 4096`, and extends HadaCore with a clean
  two-pass factorized tensor-core `hadamard_transform_28N` path (`FWHT_N` +
  `H_28` MMA contraction for `N in {256, 512, 1024}`) so L2 no longer falls back
  to L1 Dao on `28N` workloads.

Licenses are copied into the hidden image with the wheels.  The wrappers are
visible to repository reviewers and contain no upstream implementation.
