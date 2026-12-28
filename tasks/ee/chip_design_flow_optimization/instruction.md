# Chip Design Flow Optimization

Develop a tuner that maximizes the performance, power and area Pareto
hypervolume of a fixed full Ibex processor implemented with Yosys, OpenROAD
and SKY130HD.

Implement `tune(config: dict, evaluator) -> None` in
`/app/OpenROAD-flow-scripts/tools/AutoTuner/src/autotuner/flow_tuner.py`, with
settings in `/app/config.yaml`. Other `/app` files are editable except the
restored `/app/interface.py` and `/app/parameter_domain.json`. Only the domain's
nine typed, quantized parameters reach the physical flow (`REMOVE_ABC_BUFFERS`
is pinned to `1` in the trusted flow). Within each profile, RTL, TT/25°C/1.8 V
libraries, switching assumptions, tools and physical checks are fixed. Local
`dev_evaluate.py` and `loop-test` run the public feedback profile (`ibex_core`,
15.0 ns SDC); final verification runs a distinct grader-only `ibex_core` profile
normalized against its own measured default (`evaluator.baseline`), so your
tuner should discover strong Pareto fronts online across the active profile.

Read `/app/interface.py` for the evaluator API, including `evaluate`, `wait`,
`limits` and `remaining()`. The public `/opt/flow/dev_evaluator/pipeline/`
contains `step_1_submission.py` for capture limits, exclusions and links,
`eda_broker.py` for result records, and `eda_flow.py` / `metrics.py` for physical
validity and PPA extraction. Use `/app/.venv/bin/python /app/dev_evaluate.py --help`
for local experiments.

Scoring captures and relocates your source and installed `/app/.venv`, then
reruns the tuner offline with read-only source. Resolve data through
`evaluator.source_dir` and write state under `evaluator.workdir`. Install
packages non-editably and reinstall after source edits (for example,
`uv pip install --offline --no-build-isolation /app`): capture does not install
packages or repair editable paths. Use `sys.executable -m` for installed Python
subprocess modules; parent `sys.path` changes are not inherited. Keep raw traces
outside `/app` and stop local experiments before formal evaluation.

Use `grt` for global-route feedback and `post_route` for scored implementations.
Only valid post-route observations completed during the fresh search contribute:

```text
c = (T_clk - worst_setup_slack_ns, total_power_mW, standard_cell_area_um2)
z[j] = 100 * c[j] / measured_default[j]
score = HV(non_dominated(z), reference=(150,150,150))
```

where `T_clk` and `measured_default` belong to the active profile (15.0 ns in
the public feedback profile, and a distinct grader-only profile in final
verification; the active clock period is owned by the evaluator and not
exposed in `evaluator.domain`).

All costs are minimized. Power is vectorless; area is standard-cell area.
Negative setup slack increases delay; hold violations invalidate the point.
The untuned reference uses a fresh evaluation of all published defaults. The editable NSGA-II starter remains available as an example search. The default contributes only if evaluated. Failed or incomplete jobs contribute
nothing; ordinary budget exhaustion preserves completed results. Submission,
tuner, protocol or trusted-evaluator failures invalidate the run.

You have 32 CPUs, 64 GiB RAM and no GPU. Each evaluation has a
7200-second wall-clock limit; use `evaluator.remaining()` for available search
time and `evaluator.limits` for job, concurrency and query limits. Each run permits
1 MiB of combined tuner stdout/stderr logs, 16 MiB of cumulative evaluator-request bytes
and 64 KiB per protocol message; exceeding any limit invalidates the run.

## Feedback

`loop-test submit` runs a fresh search on the public feedback profile and returns
aggregate hypervolume, validity and diagnostics. You have 10 calls, each capped
at 7200 seconds; launched failures and cancellations count, and feedback consumes
research time. Keep the original client alive for its result; see
`loop-test --help` for controls. After you finish, your source is rerun
independently on the distinct grader-only final profile normalized against its
own measured default. Setup, search, scoring and cleanup must all fit within
7,200 seconds (2 hours). This run does not use a feedback call.

`loop-test` reports caught evaluation failures as `ok:false`
with `evaluation_failed` or `evaluation_timeout` and no scores.
The attempt still counts; detailed evaluator diagnostics remain private.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
