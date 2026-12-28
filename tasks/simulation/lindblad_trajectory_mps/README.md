# lindblad_trajectory_mps

**Lindblad trajectory MPS**

Reduce dynamical error in open quantum spin-chain simulation under a fixed
trajectory-MPS budget. The editable policy controls unravelling, integration
and update scheduling, and the same-path estimator.

[Instructions](instruction.md) · [Configuration](task.toml) ·
[Reference methods and provenance](solution/reference.md)

`environment/` supplies the public `/app` workspace. `tests/` supplies the private
worker, scorer, signed ladder and maintenance checks. `solution/L1` through
`solution/L3` contain the complete selected policies installed by
`solution/solve.sh`.

The immutable archive is commit
[`e582bfedc259a80b1e5535d1bafe123c399a43a3`](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/simulation/lindblad_trajectory_mps).
It preserves the original `solution/reference.md`, `authoring/l3_search/`
(including raw measurements, manifests and frozen candidates), and the associated
research tests at their original paths. Historical section numbers and authoring
paths in retained metadata or source comments refer to that archive.
