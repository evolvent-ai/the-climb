"""L2 reference policy — unravelling: projector-jump.

Human SOTA. Same as L1 except the unravelling member: every Pauli
channel takes the projector pair P_{a,+-} = (I +- sigma_a)/2 at
rate 2*gamma. Froehlich et al., arXiv:2607.01323 (2026), develop
this projector-jump unravelling and show it gives state-independent
hazards and closed-form variance laws; it is measured stronger than
the analog member of L1 on this panel.
"""

PAULI = ("x", "y", "z")
MEMBER = "PAULI_PROJECTOR_"


def choose_unravelling(stats):
    """Replace every Pauli channel of this site by the projector-jump member."""
    return {"kind": "CHANNELWISE",
            "ids": [(MEMBER + c) if c in PAULI else "STD"
                    for c in stats["channels"]]}
