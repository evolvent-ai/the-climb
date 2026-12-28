# L1: RATuner OpenROAD reference

This is the independent OpenROAD implementation of RATuner, DATE 2026,
[DOI 10.23919/DATE69613.2026.11539076](https://doi.org/10.23919/DATE69613.2026.11539076).
Earlier measurements of 173923.27663343144 and 173926.0386720755 HV remain in the historical
records. The nine-parameter final-profile score is 206318.5484628284 HV.
The [level metadata](../../tests/ladder/l1/meta.yaml) binds the first formal
seed-0 measurement on that profile. The method source and configuration are unchanged.

[source/](source/) contains the seven selected online source/config files:

- Install `task_tuner.py` as
  `/app/OpenROAD-flow-scripts/tools/AutoTuner/src/autotuner/flow_tuner.py`.
- Install `__init__.py`, `domain.py`, `engine.py`, `model.py` and `prior.py`
  under the sibling `autotuner/ratuner/` package.
- Install `example_config.json` as `/app/config.yaml`. The captured environment
  supplies CPU PyTorch and the public `assets/semantic_prior.json` with its
  applicability binding.

The method uses a document-conditioned causal encoder, VAE, online QoR/deep-kernel
GP and Thompson selection, with fresh `post_route` observations only. Its stage
mask follows logical parameter groups; it is not a claim about exact first-use
chronology in the physical flow.

Each fresh measurement records its actual captured source
and environment identities. Original full-tree identities and measured values
remain attached to their historical receipts; [reference.md](../reference.md)
describes the evaluation and qualification contract.
