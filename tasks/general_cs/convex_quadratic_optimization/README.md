# convex_quadratic_optimization

**Convex Quadratic Optimization**

Build an anytime GPU solver for convex quadratic objectives, convex quadratic
inequalities and box bounds. The fixed panel has six large structured profiles
and two dense PSD controls, with four private cases per profile and two public
development cases per profile. Structured profiles each store 8 GiB of float64
constraint factors; compact inputs regenerate those factors. Independent KKT
certificates supply the scoring truth.

The metric rewards time to ten objective/feasibility targets under a 120-second
process cap per case, then combines profile means as
`0.8 * mean + 0.2 * minimum`. The controlled families support comparisons of
curvature, operator shape and active-set geometry. The planted optima, structured
profiles and wall-clock metric are benchmark adaptations.

[Instructions](instruction.md) and the installed public interface define the
submission and resource contract; [task.toml](task.toml) pins the image and inputs.
`environment/` contains the public workspace, `tests/` contains the protected
evaluator and fixed handout, and `solution/solve.sh` installs a selected reference
bundle. [Reference methods](solution/reference.md) records the exact APDB, IPM
and agent-produced implementations, source identities and signed-evidence limits.

Maintained by **The Climb**. The dense controls and APDB reference draw on
Aybat and Wang's [rAPDB study, arXiv:2605.29291v1](https://arxiv.org/abs/2605.29291v1).
The conventional IPM follows Boyd and Vandenberghe, *Convex Optimization*,
Section 11.7, and [Mehrotra's predictor-corrector method](https://doi.org/10.1137/0802028).
These references are independently implemented task adaptations under the
repository's [MIT license](../../../LICENSE). The reviewed rAPDB repository has
no LICENSE and its code is not redistributed. All cases are task-generated, with private
certificates and roots kept in the grader. The original paper-download and TeX
hashes remain in the [immutable source receipt](git:a227673d9e3a8b427f14fb7cca927786fe0b9a7d:tasks/general_cs/convex_quadratic_optimization/CASE_SOURCES.json).
