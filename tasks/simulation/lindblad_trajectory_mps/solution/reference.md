# Reference methods and provenance

In the prepared task image, bash solution/solve.sh installs the four L3
modules and the standard empty configuration. Set TASK_ORACLE_RUNG to L1 or
L2 for the historical author methods. Each run starts from a fresh image.

| Level | Method | Origin |
| --- | --- | --- |
| L1 | SDC schedule, capped two-site TDVP, Hadamard mixing of the first two collapse operators, sample mean | Chen, Bao and Choi, *Optimized Trajectory Unraveling for Classical Simulation of Noisy Quantum Dynamics*, PRL 133, 230403 (2024), [DOI](https://doi.org/10.1103/PhysRevLett.133.230403), [arXiv:2306.17161](https://arxiv.org/abs/2306.17161). |
| L2 | SDC schedule, capped two-site TDVP, Pauli projector-jump unravelling, sample mean | Fröhlich, Sander, Eigel, Wille and Hintermüller, *Noisy quantum circuit simulation with the tensor jump method*, [arXiv:2607.01323](https://arxiv.org/abs/2607.01323); upstream [MQT YAQS](https://github.com/munich-quantum-toolkit/yaqs). |
| L3 | Short-time diagnostics followed by adaptive TDVP updates and unravelling | Fable 5.2, selected source from trial 7YAEfc2. |
| L4 | E = 0.004 with gamma = 1 | The documented stretch target is unchanged. Exact agreement has E = 0. |

The task implementations follow the operator families cited above. Full
attribution and provenance of L1 and L2 remain in their metadata. The L3
policy reads the initial magnetization and early output statistics, uses
a low-variance rotation estimate for the field and selects time windows
for dynamic TDVP. It alternates sweep directions, uses a two-site updater
with local marginal restoration outside those windows, chooses equivalent
jump operators and reports the ordinary trajectory mean. These decisions
use aggregate statistics available through the public policy interface.

## Scoring and qualification

The private worker generates six L = 10, T = 5 cases per panel with
128 identities, a bond cap of 8 and a 0.1 time step. It alone emits
predictions. The group-averaged normalized RMSE E decreases with better
agreement. Scoring is a fifty-panel mean on fresh final labels.
The separate signing grid is the fixed feedback reference and the ordered
labels FORM000 through FORM399. The final trial and the 400-label signing
cohort serve different purposes.

The measured L3 mean is 0.01067602209748315, with sample standard
deviation 0.00022363583208575454. The q95 target is 0.010731199328911535
under fifty-panel-v2-q95-clear. The score uses 50 labels per evaluation
and the signature uses all 400. The signed means are the continuous
reward anchors. The q95 targets describe operational self-equivalence.
The tie floor comes from the signed L2 single-panel spread.

[The L3 metadata](../tests/ladder/l3/meta.yaml) binds the source, signing
vector, panel definition, raw prediction archives and per-batch receipts.
Each of the eight batches per freshly measured policy covers fifty consecutive labels.
The three full signing vectors were measured on the same image. The two-label checks of the historical lower vectors are archived separately. Their scores do not contribute to any new signed mean. L1 and L2 retain exactly the same source bytes and attribution.

Recompute the signatures with
tests/ladder/sign_record.py and the analytic and bootstrap checks with
tests/ladder/calibrate.py after staging the protected files listed in
tests/ladder/evidence_manifest.json.

The archive section below concerns the earlier author reference. The
historical source, parameter search and claims about that earlier method
are separate from the current L3 policy.

## Immutable evidence archive

The complete construction record is
[`solution/reference.md` at e582bfedc259a80b1e5535d1bafe123c399a43a3](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/simulation/lindblad_trajectory_mps/solution/reference.md).
Numbered section references in retained source and metadata resolve to that
record: sections 3 and 6 explain scale and attribution, 10 and 13 discuss L3's
method and tuning limits, 15 describes calibration, and 18 records image and
acceptance evidence.

That commit also preserves the
[`authoring/l3_search/`](git:e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/simulation/lindblad_trajectory_mps/authoring/l3_search)
research tree and its tests. Its candidate is separate from the selected
`solution/L3`.

For an archived cohort analysis, extract the original bytes and pass the path
explicitly to the retained calibration tool:

```bash
git show e582bfedc259a80b1e5535d1bafe123c399a43a3:tasks/simulation/lindblad_trajectory_mps/authoring/l3_search/formal_scores.json > /tmp/lindblad-formal-scores.json
python3 tests/ladder/calibrate.py --cohort /tmp/lindblad-formal-scores.json
```

Run the calibration command from this task directory in a prepared compute
environment. Signed numeric fields and scientific source bytes remain unchanged.
