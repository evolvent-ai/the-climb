"""L1 reference policy — schedule and updater.

Second human SOTA. Both human rungs run the standard Monte-Carlo
wave-function operator ordering ("SDC": the jump decision is taken
on the state at the *start* of the dissipative interval, before the
deterministic decay layer, as in Dalibard, Castin and Molmer,
PRL 68, 580 (1992)), so that L1 and L2 differ ONLY in the
unravelling and the comparison between them is clean. The starter's
naive Lie-Trotter "CDS" ordering is worth 0.4% on this panel; the
unravelling is worth 3-10%.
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
