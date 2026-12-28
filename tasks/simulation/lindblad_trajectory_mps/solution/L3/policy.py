"""Alternate the sweep direction and adapt the duration of rank-gated TDVP."""

from . import case_state

WANT_SWEEP_SCHMIDT = False


def plan_macro(ctx):
    case_state.begin_macro(ctx)
    order = "SDC" if ctx["model"] == "tfim" else "CDS"
    return {
        "use_sampling": False,
        "direction": "LR_FIRST" if ctx["macro_index"] % 2 == 0 else "RL_FIRST",
        "primary_order": order,
        "transient_order": order,
        "coupling": "INDEPENDENT",
    }


def choose_updater(stats):
    case = case_state.current
    step = stats["macro_index"]

    # Start with two-site sweeps to populate the bond spaces. Use a
    # rank-gated sweep during early growth, then recover local marginals
    # with two-site LMR as entanglement accumulates near the bond cap.
    if case.model == "xxx":
        dynamic = case.wall and round(0.3 / case.dt) < step <= round(3.4 / case.dt)
    else:
        # Stronger transverse rotation brings the crossover forward.
        # These clipped linear fits use time in units of 1/J.
        g = case.field
        if g is None:
            dynamic = step > 1
        else:
            if case.wall:
                end = max(2.2, min(3.1, 6.4 - 4.0 * g))
            else:
                end = max(2.4, min(2.8, 5.0 - 2.5 * g))
            dynamic = 1 < step <= round(end / case.dt)
    return "DYNAMIC_TDVP" if dynamic else "FIXED_2TDVP_LMR"
