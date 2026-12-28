# Upper bound on final_score

The fixed scorer in tests/pipeline/step_3_scorer.py applies _clamp01 separately
to the P2 score and to the P3 hypervolume divided by H_REF = 200. It maps
nonfinite arguments to zero and bounds finite arguments between zero and one.

For any submission the function returns one half of the sum of these two
numbers, so 0 <= final_score <= 1. A malformed submission receives zero.
Equality at the upper end requires both terms to reach their caps.

This bound follows from the score definition. It makes no claim that the
physics or the allotted budget admits a design attaining it. The L4 endpoint
is 1.0 with gamma = 1.0. P2, P3 and the signed L1 through L3 remain unchanged.
