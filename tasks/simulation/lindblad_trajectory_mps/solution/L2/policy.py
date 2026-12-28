"""L2 reference policy — schedule and updater.

Identical to L1's schedule (standard MCWF "SDC" ordering) so that
the only difference between the two human rungs is the unravelling
member. Worth -7.0% against L1 on this panel.

Human SOTA. Same as L1 except the unravelling member: every Pauli
channel takes the projector pair P_{a,+-} = (I +- sigma_a)/2 at
rate 2*gamma. Froehlich et al., arXiv:2607.01323 (2026), develop
this projector-jump unravelling and show it gives state-independent
hazards and closed-form variance laws; it is measured stronger than
the analog member of L1 on this panel.
"""

WANT_SWEEP_SCHMIDT = False


def plan_macro(ctx):
    return {
        "use_sampling": False,
        "direction": "LR_FIRST" if ctx["macro_index"] % 2 == 0 else "RL_FIRST",
        "primary_order": "SDC",
        "transient_order": "SDC",
        "coupling": "INDEPENDENT",
    }


def choose_updater(stats):
    # The capped two-site update. The rank-gated alternative was measured to be
    # far worse in this regime: with chi = 8 well below what the state needs,
    # its gate falls back to one-site updates everywhere and the projection
    # error exceeds the truncation error it avoids (solution/reference.md 8.x).
    return "FIXED_2TDVP"
