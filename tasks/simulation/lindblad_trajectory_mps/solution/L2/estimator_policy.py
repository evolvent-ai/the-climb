"""L2 reference policy — estimator.

Human SOTA. Same as L1 except the unravelling member: every Pauli
channel takes the projector pair P_{a,+-} = (I +- sigma_a)/2 at
rate 2*gamma. Froehlich et al., arXiv:2607.01323 (2026), develop
this projector-jump unravelling and show it gives state-independent
hazards and closed-form variance laws; it is measured stronger than
the analog member of L1 on this panel.
"""


def choose_estimator(stats):
    return {"kind": "MEAN"}
