# phase_space_sampling: reference methods

Baseline, L1, and L2 are anchored to **five complete training/sampling/scoring seed
panels per rung** recorded on two L20X GPUs using a host jail stand-in. L3 is
anchored to a complete training, dual-seed sampling, log-prob, and five-gate
scoring evaluation on the published runtime image.

L1 is Pepper's VEGAS-type adaptive separable grid with adapted helicity weights.
L2 is the helicity-conditioned continuous normalizing flow of Bothmann et al.,
trained by weighted flow matching and iterative sampling with an MLP vector
field and exact-divergence RK4 density. L3 combines an adaptive VEGAS proposal,
a three-member physics-informed residual neural ensemble (incorporating
Held-Karp dynamic programming over 720 QCD color-ordered paths), and exact
two-stage analytic upper-bound rejection sampling normalized by a single saved
quasi-Monte Carlo scalar `log Z` shared between sampling and standalone
`log_prob` evaluation (`eps_0.001 = 0.982271`). The baseline samples uniform
Chili coordinates and helicity. L4 is the definitional unweighting-efficiency
bound ε ≤ 1.

The installed Pepper training library and sampler library have separate paths
and visibility. Training may use matrix elements; sampling must produce events
and densities without a matrix-element call. The current `instruction.md`,
fixed interface and declared `task.toml` budgets govern replay.

The protected scorer loads `_handout/lib/ps` and evaluates Pepper once on the
concatenated dual-seed proposals (`65,536 + 65,536` blocks final; `16,384 +
16,384` blocks in `loop-test`, drawn in separate Pepper-free jails sharing the
sampling wall with fresh hidden seeds and read-only staged checkpoints limited
to 2,000 files, 1 GiB, and no symlinks/hardlinks/ELF/Pepper data tables). Any
non-finite weight fails closed (`checks.integral_check` returns `ok: False`,
`metric.unweighting_efficiency` returns `nan`, and `all_weights_finite` is
required for `correctness`). Both `sample()` outputs (`log_q in [-650, 650]`)
and separate-jail per-event `log_prob(y, h)` probes (4,096 distinct-block
candidate events mixed and shuffled with 4,096 draws from `r = 0.5 U + 0.5
q_vegas_ref`, permitting `-inf` and `< -650` for out-of-support cuts and
low-density corners) are verified. Correctness requires passing five fail-closed
gates: total cross-section `integral_check` (`|z| <= 5.0`), hidden 112-bin
differential cross-section and `g`-quantile `differential_check` (`|z| <= 5.5`
with low-ESS protection and a bounded-weight missing-mass guard), dual-seed and
cross-block `uniqueness_check` (intra-block quantized duplication is diagnostic
only, allowing shared intra-block cosets), shuffled `self_consistency_check`,
and strictly bounded Meng-Wong `bridge_sampling_check` (`|z| <= 5.0`). Legacy
`1/q` volume calibration remains diagnostic. Block standard errors treat the
original ordered 32-event blocks as independent. The installed protected helper bytes select these computations.

The canonical ladder files preserve exact values, source identities and signatures:

- [L1 metadata](../tests/ladder/l1/meta.yaml): pepper_vegas_grid. [10.1016/0021-9991(78)90004-9](https://doi.org/10.1016/0021-9991(78)90004-9) [Upstream source](https://gitlab.com/spice-mc/pepper).
- [L2 metadata](../tests/ladder/l2/meta.yaml): cnf_flow_matching_iterative. [10.1103/PhysRevLett.137.091902](https://doi.org/10.1103/PhysRevLett.137.091902)
- [L3 metadata](../tests/ladder/l3/meta.yaml): physics_surrogate_two_stage_rejection (`0.982271`).
- [L4 metadata](../tests/ladder/l4/meta.yaml): L4.

Selected reference implementations remain under `solution/`; `solve.sh` installs
the declared reference into the task image. Retained upstream notices and bundled
licenses continue to apply. Build and replay use the fixed task environment.
