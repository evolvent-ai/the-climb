# L3 reference for multi-fidelity PPA optimization

This candidate adapts an archived GPT-6.2 Astra tuner for the fixed Ibex and
SKY130HD task. It uses three Gaussian processes to optimize delay, power and
standard-cell area together. Each search starts with the evaluator's seed,
domain and measured baseline.

## Search

The evaluator's default is the only initial post-route request. The tuner
generates its global-route experiments from the public domain. It screens the
default to estimate the discrepancy between fidelities and flips each Boolean
parameter separately. A randomized Latin hypercube stratifies each dimension
over its full admissible range. Each numeric stage receives a trial with other
stages at their defaults. Requests depend on the current admission budget.
[config.yaml](source/config.yaml) controls the sampling pool size and the
initial share of worker time devoted to screening.

The model learns shared categorical, stage and joint effects across both
fidelities, along with a post-route correction. Numeric distances are scaled
by the root mean square difference between two independent uniform draws on
each dimension's lattice. The measured default supplies a prior at normalized
cost 100 for each objective. The tuner samples globally and around promising
designs, then ranks proposals and screen promotions by expected hypervolume
improvement, feasibility and completion time. Weighted success counts and
log-time regression update those estimates from this run. Forecasts of
pending jobs discourage redundant work.

Only the evaluator scores completed, valid post-route observations, including
the default only if newly evaluated. The tuner has no saved observations.
Completion order and wall time can affect the trajectory even with a fixed seed.

## Installation and measurement

[solve.sh](../solve.sh) checks the four source files against
[SHA256SUMS](SHA256SUMS) and maps the entry from `task_tuner.py` to
`flow_tuner.py`. The existing helper names `task_domain.py` and
`task_glm_b.py` are retained for the task's packaging checks. They contain
the proposal generator and the two-fidelity model, respectively.

The checksums identify this method's source. The [L3 measurement
index](../../tests/ladder/l3/meta.yaml) binds the complete captured APP,
evaluator, installed environment and original seed-0 physical run.
The task retains local_hv as its installer key.
