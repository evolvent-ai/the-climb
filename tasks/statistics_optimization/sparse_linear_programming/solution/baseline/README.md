# Basic GPU LP starter

The starter implements fixed-step primal–dual hybrid gradient with full-history
ergodic averaging. Its fixed primal and dual steps satisfy
`tau * sigma = (0.998 / estimated_norm(A))^2`; the primal weight is one in the
scaled coordinates. It checks the averaged primal and dual certificate at
regular intervals and returns it through the task's common certificate adapter.
The average continues over the complete solve.

The primal projection is `x+ = project_[lv,uv](x - tau*(c - A^T y))`.
The dual update uses `2*x+ - x` and the conjugate projection for `[lc,uc]`.
Sparse matrix operations, scaling and presolve/postsolve come from the pinned
solver infrastructure. This elementary first-order method is the optimization
starting point. Complete published human solvers supply the L1 and L2 references.

Algorithm reference: A. Chambolle and T. Pock, “A First-Order Primal-Dual
Algorithm for Convex Problems with Applications to Imaging,” Journal of
Mathematical Imaging and Vision 40, 120–145 (2011),
https://doi.org/10.1007/s10851-010-0251-1.

The canonical starter source is `environment/source/`; its exact tree digest is
recorded in this directory's `provenance.json` and checked by the maintenance suite.
The installed single-target loop-test measured all twenty attempts at their
60-second process cap, with overall credit zero and total wall time 1360.6 s.
Its report and execution receipt are included in the calibration bundle under
`provenance/studies/rerun-full-loop-test-v1-starter/`.
