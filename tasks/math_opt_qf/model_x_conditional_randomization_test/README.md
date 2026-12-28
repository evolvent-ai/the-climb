# model_x_conditional_randomization_test

**Model-X Conditional Randomization Test**

Develop a calibrated, powerful test of `X ⟂ Y | Z` when source and target have
identical distributions, all variables are continuous and the supplied
conditional generator for X given Z is exact. This is the scientific Level 1
reconstruction task. Its fixed private panel contains 10,000 null datasets and
1,280 alternatives across 20 formal families and five blocks. Strict validity and nondegeneracy checks gate power utility; calibration and
generator efficiency are reported as diagnostics. Its scope is empirical
comparison over the disclosed generator family.

[Instructions](instruction.md) and the installed interface define the API,
finite-draw correction, generator accounting and execution limits.
[task.toml](task.toml) pins the image and inputs. `environment/` contains the
public simulator and development evaluator; `tests/` contains the protected
fixed-panel evaluator, handout and live L1–L3 reference copies.
`solution/solve.sh` installs a selected reference. Feedback uses fresh shorter
simulations with relaxed checks; final uses the fixed strict panel.

Maintained by **The Climb**. The independently implemented CRT references
use residual statistics in the context of Shah and Peters'
[*Generalised Covariance Measure*](https://doi.org/10.1214/19-AOS1857) and
Niu, Chakraborty, Dukes and Katsevich's
[*Reconciling Model-X and Doubly Robust Approaches to Conditional Independence
Testing*](https://doi.org/10.1214/24-AOS2372). L3 is the recorded Codex/OpenAI
`gpt-5.6-sol` exact-generator CRT. [Reference methods](solution/reference.md)
details each adaptation, provenance and evidence boundary. Task implementations
use the repository's [MIT license](../../../LICENSE); observations are generated
by the task, with official roots and truth kept private.

The signed candidate uses precomputed anchors from the fixed 11,280-case
panel. The independent 56,400-case validation sample checks the references
only. Scoring keeps the fixed panel and its validity checks.
[Reference calibration](solution/reference.md#reference-calibration)
documents the measurements and the historical comparisons.
