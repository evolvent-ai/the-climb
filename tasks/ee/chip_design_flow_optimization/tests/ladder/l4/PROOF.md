# L4 scoring proxy and nonnegative-cost ceiling

The class-6 endpoint uses the entire measured gain from the untuned default
B to L3 once more. With the three reference coordinates fixed at 150,

    H = min(150³, L3 + (L3 − B))
      = min(3375000, 234872.4338053802 + (234872.4338053802 − 125000))
      = 344744.8676107604.

The normalization maps the default to (100, 100, 100), so B = 50³.
The old endpoint extrapolated the much smaller gap between L2 and L3.
A measured search exceeded that endpoint. This revision followed that
observation. Only the frozen reference values enter the new formula.
The upper segment uses gamma = 1. A further gain of 109872.4338053802 HV
earns the last point, with a linear interpolation up to the cap.

H is a scoring target. Future searches may exceed it. The rigorous upper
bound derived below is much looser. Using that bound for scoring would
compress feasible improvements above L3. Raw HV, the lower segments and
the strict 2000 HV clear margins are unchanged.

## Nonnegative-cost box-volume sanity proof

Let S be the finite set of complete, valid post-route observations from one
search. The actual scorer requires finite strictly positive delay, power and
standard-cell area, and a finite strictly positive default for each quantity.
Consequently every normalized coordinate z_j = 100 c_j / c_default,j is
strictly positive. The reference is r = (150, 150, 150).

A point contributes only when all three coordinates are below the corresponding
reference coordinate. Its dominated box is

    B(z) = [z_C, 150] x [z_P, 150] x [z_A, 150].

Every such box is contained in [0,150]^3. Taking any finite union, or removing
dominated points, cannot enlarge that containing box. Therefore

    HV(S; r) <= volume([0,150]^3) = 150^3 = 3,375,000.

This remains true under the fixed 128-point post-route cap and 6,900-second
inner search limit, and under any smaller budget. It does not assume that all
admitted points finish, that their physical results are deterministic, or that
the three objectives are independent. Failed and low-fidelity points make no
contribution. The empty archive has HV zero.

Equivalently, relax the physical design problem to all nonnegative objective
vectors and drop the time/call constraints. The relaxed problem has optimum
3,375,000 at the ideal point (0,0,0). It contains every physically allowed result,
so its optimum upper-bounds the original problem. For a nonempty finite archive
of strictly positive vectors, let m_j be the smallest coordinate along axis j.
Then HV <= product_j(150-m_j) < 150^3 when there are contributing points. A real
finite-cell implementation cannot realize simultaneous zero delay, power and
area. The box bound is unreachable for the physical task; floating-point rounding
does not constitute a physical-achievability argument.

## Scope and validation

There is no certified positive technology-specific floor for delay, power
or area here. Minima from a finite pool of designs constrain that pool only.

The grader checks positive normalized costs and computes HV in
`pipeline/metrics.py`. The reward loader in `pipeline/ladder_reward.py`
verifies the digests of this proof and the measurement receipts, checks
`type = proxy`, `class = 6`, `bound_kind = baseline_to_l3_gain_v1` and
`gamma = 1`, then derives H from the measured anchors and reference point.
The scoring change has its own evaluator fingerprint. Measurement signatures
retain the original physical profile and evaluator identities.
