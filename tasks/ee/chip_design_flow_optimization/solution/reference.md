# Physical-flow references and reproduction

The [task](../instruction.md) scores complete, valid post-route measurements from a fresh search.
Version `flow-default-point-v2` changes the zero anchor after the original NSGA-II run scored above L1 and L2.
The legacy search and its full first-round measurements remain in the protected history.
Its first score of 221012.62499190908 HV remains attached to the original method.
The new anchor consumes one real measurement of the published default configuration.
Its value comes from that run. The separately measured normalizer supplies the denominators
for the three costs and adds no observation.

| Reference | Source and provenance |
| --- | --- |
| Zero | [Untuned task defaults](default_point/README.md), one post-route job. |
| L1 | [RATuner](L1/README.md), independent OpenROAD implementation, [DATE 2026](https://doi.org/10.23919/DATE69613.2026.11539076). |
| L2 | [MOTPE](L2/README.md), official Optuna adapter, [JAIR 2022](https://doi.org/10.1613/jair.1.13188). |
| L3 | [Multi-fidelity Gaussian-process search](L3/README.md) from GPT-6.2 Astra. |
| L4 | Class-6 proxy 2 × L3 − untuned default, capped by the [nonnegative-cost ceiling](../tests/ladder/l4/PROOF.md). |

## Selection

The three search methods retain their first original formal seed-0 measurements.
They use the same nine-parameter final profile, measured normalizer, physical evaluator,
installed environment and two-hour ceiling as the new zero anchor. The zero method stops
voluntarily after its first charge. GRT feedback never contributes to the measured HV.
The version change followed inspection of the original ordering. This comparison describes
the selected task and makes no claim about general superiority or statistical significance.
Every additional run and every failure remains diagnostic. No averages, maxima or
post-measurement alternatives enter the anchor selection.

| Anchor | Hypervolume |
| --- | --- |
| Untuned default point | 125000.0 |
| L1 | 206318.5484628284 |
| L2 | 213762.96929266836 |
| L3 | 234872.4338053802 |
| L4 | 344744.8676107604 |

Each adjacent gap must exceed 2000 HV. Continuous reward uses the exact anchors.
A discrete clear requires a score strictly above its target plus 2000 HV.
L4 repeats the full improvement from the untuned default to L3. Its exponent is one.
This empirical target can be exceeded. The 150³ box volume bounds every feasible HV.

## Reproduction

The [specification](../tests/ladder/spec.json) uses precomputed references because each
search may consume the full budget. `verify.py` always scores the submitted tuner live.
Measurement indexes bind the original final-verifier receipts, full APP captures, installed
venv and evaluator. These indexes preserve the original Harbor format. Raw evidence is protected.

[solve.sh](solve.sh) checks the selected L3 payload before installing it.
Fresh trials use the unchanged final verifier.
