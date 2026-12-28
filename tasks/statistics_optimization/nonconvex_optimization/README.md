# Nonconvex optimization

Design a first-order optimizer for shifted, rotated and warped objectives with
unknown optimal values. The three families are transformed Rosenbrock, quartic
valley and Lévy-like functions. Each private panel contains 36 cases across
18 equally weighted cells. Feedback and final verification use disjoint panels.

The score measures how quickly the optimizer reaches 13 normalized-regret
targets. The query budget is 6,000 for dimension 640, 4,000 for dimension
2,560 and 2,500 for dimension 10,240. Final verification evaluates the candidate
and compares it with signed baseline, L1, L2 and L3 anchors on the final panel.
The upper bound is 1 and the horizon exponent is 1.

See [the instructions](instruction.md) for oracle accounting, resource limits
and failure handling. [Reference methods](solution/reference.md) describes
the algorithms, transformations and signed evidence. The image is pinned in
[task.toml](task.toml). The reference installer is `solution/solve.sh`.

Maintained by **The Climb**. The construction adapts
[COCO/BBOB's large-scale blocks](https://arxiv.org/abs/1903.06396v2) and
asymmetry transformation. Task-authored code uses the repository's
[MIT license](../../../LICENSE). All optimization instances are task-generated. Reviewed paper and implementation
receipts remain in the [immutable source record](git:a227673d9e3a8b427f14fb7cca927786fe0b9a7d:tasks/math_opt_qf/nonconvex_optimization/CASE_SOURCES.json).
