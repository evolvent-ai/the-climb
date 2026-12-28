# Lindblad trajectory MPS

Improve the accuracy of open quantum spin-1/2 chain simulation by choosing the
unravelling, coherent update schedule and same-path estimator under a fixed
trajectory-MPS budget.

Edit `/app/config.yaml` and the callback package `/app/candidate/`:
`policy.py` defines `plan_macro` and `choose_updater`, `unravelling_policy.py`
defines `choose_unravelling`, and `estimator_policy.py` defines `choose_estimator`.
Their module docstrings specify timing, statistics, schemas and legality;
`/app/oqmd/plans.py` and `channels.py` define validation and generator preservation.
`/app/interface.py` is the only fixed public file. It defines the UTF-8 YAML
config contract (200,000 bytes), optional `configure(config)` hooks and import
order. Keep helper code/data inside `candidate/` or `config.yaml`; these are the
captured source paths. Other `/app` code provides editable development copies.
The policy exchanges JSON statistics and plans with a separate trusted simulator,
with no tensors or submitted predictions.

Scoring uses your live `/app/.venv` without dependency re-sync. Install packages
during research; policy execution is unprivileged and offline with read-only
source, so files/packages must be world-readable. The trusted simulator uses a
separate interpreter.

The open-boundary Hamiltonians are

```text
H_TFIM = -J sum_i Z_i Z_(i+1) - g sum_i X_i
H_XXX  = -J sum_i (X_i X_(i+1) + Y_i Y_(i+1) + Z_i Z_(i+1)) - h sum_i Z_i.
```

Both the six-case feedback panel (`loop-test`) and the disjoint six-case unseen
final panel have two cases in each noise group:
`relaxation_dephasing`, `pump_loss_transport` and `unital_monitoring`.
Their support is `L = 10`, `J = 1`, `g` in `[0.5, 1.4]` and `h` in `[0.5, 1.0]`,
`T = 5`, with nonzero local rates in `[0.002,0.007]` and `all_zero`, `neel`
(`0101...`), `domain_wall` (zero left, one right) initial states (`XXX` with
`neel` initial state is not scored at this fixed bond budget). Sites start at zero; `Z|0>=+|0>`.
Collapse operators are ordered `sqrt(g_minus) sigma^-`, `sqrt(g_plus) sigma^+`,
`sqrt(g_x) X`, `sqrt(g_y) Y`, `sqrt(g_z) Z`; use each site's `stats["channels"]`.
Policies receive model, length, group and active channels, but no exact
couplings, rates, hidden references or final seed labels.

For the observables in `/app/oqmd/observables.py`, compute
`z=((prediction-reference)/2)^2`. Average over positive output times, then
observables, then the two cases per group; take the square root for each group.
The metric `E` is the unweighted mean of these three group NRMSEs; lower is
better. References are full-density numerical solutions converged to about
`1e-13` per point. `/app/oqmd/scoring.py` defines the metric, invalidity rules and
feedback encoding. Invalid submissions receive `E=1` and no reward.

The fixed budget is 128 trajectory identities per case, bond dimension
`chi<=8`, macro step `dt=0.1`, and output times `0,0.2,...,T` (zero is unscored).
A complete six-case panel has 1080 seconds including imports, compilation and
policy work, six single-BLAS-thread workers and 16 GiB RAM. Each callback has
300 seconds, including imports/initialization on its first call. Callback
timeouts report `runtime`; any invalid case invalidates its panel.
You have 64 CPU cores, 160 GiB RAM, 4 GiB storage and no GPU. Final scoring
runs up to ten panels concurrently; development allows four visible panels.

Twelve visible cases/references in `/app/data/` share the physics and
resource family and include nearby coupling extrapolations. Their
complete tuples and seed labels are disjoint from the hidden panel. Use
`python interface.py --config config.yaml --check` and
`python3 /app/dev.py --panel 0`; `dev.py --help` describes case selection and
reports. Local runs consume research time and compute but no feedback calls.
`dev.py` blocks and may be quiet; it permits one live process per panel.
Keep the original development process alive for its result; duplicates report `BUSY`.

Leave stable `/app/candidate` and `/app/config.yaml` for final scoring.
Each submit attempts a best-effort
source snapshot of `/app/candidate` and `/app/config.yaml`; it
does not end or restart your live agent session. Snapshots are capped at 512
archive members and 64 MiB; capture failure does not fail feedback. If live
source cannot import, configure or expose every callback, the verifier tries
the most recent snapshot successfully saved by feedback,
only if that snapshot is runnable. It does not search older snapshot history
or select by score. Fallback restores only regular files/directories in those
two source paths and uses the live venv; these caps do not constrain runnable
live source.

## Feedback

`loop-test submit` evaluates the full hidden feedback panel (six cases) on a fixed seed label and returns
`valid`, ordinal `error_band` (0–7, lower is better), `runtime_bucket` and
`failure_code`, as defined in `/app/oqmd/scoring.py`. Evaluator failures return
`ok: false` with no scores and a nonzero command exit. You have 10 calls, each capped
at 1800 seconds. Launched checks count even when failed, timed-out or cancelled;
feedback consumes research time. Keep the original client alive for its result;
see `loop-test --help` for controls. Final scoring evaluates a separate unseen
six-case final panel using fresh hidden seed labels; its
score is the mean over 50 such labels against signed reference means (with q95
self-equivalence diagnostics also reported).
Every panel must finish within 1080 seconds;
one invalid or over-budget panel invalidates the submission. The full run has a
7,200-second (2-hour) total wall, including setup, all
panels, scoring and cleanup. The 6,600-second bundle deadline and per-panel
limits also apply within that total. It spends no feedback call. A partial
mean is never scored.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
