# L2: MOTPE OpenROAD reference

This is the short-budget adapter for the official Optuna 4.5.0 implementation
of **Multiobjective Tree-Structured Parzen Estimator**, Ozaki et al., JAIR 73
(2022), pages 1209–1250:
[publisher paper](https://www.jair.org/index.php/jair/article/view/13188).
Earlier measurements of 189872.7323665955 and 175530.99351865659 HV remain in the historical
records. The nine-parameter final-profile score is 213762.96929266836 HV.
The [level metadata](../../tests/ladder/l2/meta.yaml) binds the first formal
seed-0 measurement on that profile. The method source and configuration are unchanged.

[source/](source/) contains the selected method entry and parameters. Install
`task_tuner.py` as
`/app/OpenROAD-flow-scripts/tools/AutoTuner/src/autotuner/flow_tuner.py`
and `config.yaml` as `/app/config.yaml`. Optuna is already pinned in the task
environment. The adapter uses four completed startup observations, 24 acquisition
candidates, native typed variables and four-way asynchronous ask/tell. Every
point, including the default, buys a fresh physical evaluation; internal failure
penalties do not create score-bearing points.

Each historical measurement retains its original evaluator and seed-0 value.
