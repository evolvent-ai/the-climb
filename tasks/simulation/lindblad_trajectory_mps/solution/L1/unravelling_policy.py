"""L1 reference policy — unravelling: unitary mixing of collapse operators.

Second human SOTA. The unravelling of a Lindblad generator is fixed
only up to a unitary mixing of its collapse operators, and Chen, Bao
and Choi, PRL 133, 230403 (2024), show that choosing that mixing to
minimise the entanglement each jump injects lowers the cost of
trajectory simulation. This rung instantiates that freedom with the
Hadamard mixture of the first two collapse operators, which the
registry exposes as ``HADAMARD_FIRST2``.

Measured on this panel it is worth -3.0% against the starter. The
analog member of the same family, sqrt(gamma) (I +- i sigma_a)/sqrt(2),
is the weaker instantiation here (-0.7%, inside the tie tolerance), so
the Hadamard mixture is the member carried as L1. Both are the same
paper's mechanism; which member wins is panel-dependent, and on the
pre-rebalance panel the ordering was the other way round
(solution/reference.md 8.x).
"""


def choose_unravelling(stats):
    """Mix the first two collapse operators; a lone channel has nothing to mix."""
    if len(stats["channels"]) >= 2:
        return {"kind": "HADAMARD_FIRST2"}
    return {"kind": "CHANNELWISE", "ids": ["STD"] * len(stats["channels"])}
