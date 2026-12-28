"""EDITABLE — macro scheduling and coherent-updater selection.

This file plus ``unravelling_policy.py`` and ``estimator_policy.py`` form the
editable callback package. This package, its helper modules/data, and
``/app/config.yaml`` form the editable and snapshotted submission surface. The
callbacks run in a separate process from the worker: you receive plain JSON
statistics and return plain JSON plans. You never see a tensor and there is no
channel by which a number you compute yourself can reach the scorer — only the
plans below change anything.

One policy process serves one case for its whole life, and all three modules are
imported into it once. **Module-level state persists across every callback of
that case**, so a callback may remember what an earlier one saw — for instance
the case's noise group and model, which arrive in ``plan_macro``'s context and
are not repeated in the per-site unravelling statistics. Nothing carries over
between cases: each gets a fresh process.

``plan_macro(ctx) -> MacroPlan``
    Called once per macro index of a case. **Every** call for a case happens
    before ANY propagation of that case, in one batch, so ``plan_macro``
    cannot react to anything the run produces -- no bond dimension, no
    discarded weight, no earlier macro's outcome. Only ``choose_updater``,
    ``choose_unravelling`` and ``choose_estimator`` see live state. ``ctx`` carries
    ``case_group``, ``model``, ``L``, ``dt``, ``chi_max``, ``n_identities``,
    ``n_macros``, ``macro_index``, ``n_handles``, ``is_output_step`` and the
    case's active noise ``channels``. Return::

        {"use_sampling":    bool,          # frozen at macro 0 for the whole case
         "direction":       "LR_FIRST" | "RL_FIRST",
         "primary_order":   one of "CDS","CSD","DCS","DSC","SCD","SDC",
         "transient_order": same alphabet,
         "coupling":        "INDEPENDENT" | "PAIR_CRN" | "PAIR_ANTITHETIC"}

    ``use_sampling`` and ``coupling`` are read at macro 0 and frozen for the
    case; later disagreements are ignored, not rejected. ``C`` is the coherent
    update, ``D`` the dissipative layer and ``S`` the stochastic decision; the
    order string fixes the order those three run in inside one scope.

    With ``use_sampling`` false, every endpoint advances the persistent state by
    ``C(dt), D(dt), S`` and output endpoints observe it directly. With
    ``use_sampling`` true, the case opens with ``D(dt/2), S``, the persistent
    state is not advanced at endpoint 1 and advances once per endpoint from 2
    on, and each requested output endpoint spawns a transient branch that runs
    ``C(dt), D(dt/2), S`` in ``transient_order``, is observed, and is destroyed.
    A transient branch is a look-ahead of the *same* identity, not an extra
    sample: it consumes its own reserved random triple and never crosses a macro
    boundary.

``choose_updater(stats) -> "FIXED_2TDVP" | "DYNAMIC_TDVP" | "FIXED_2TDVP_LMR"``
    Called once per coherent update of one identity. ``stats`` carries ``slot``,
    ``stage`` (``"primary"`` or ``"transient"``), ``macro_index``,
    ``direction``, ``chi_max``, the ``L-1`` ``bond_dims``, the per-bond
    two-site rank bound ``rank_bound[b] = min(2*rL, 2*rR)`` and
    ``last_discarded_sq``, the squared discarded weight each bond recorded in
    the most recent coherent call of this case. Identities are advanced one
    after another, so that call is normally the preceding identity's, not this
    identity's own previous one. Setting ``WANT_SWEEP_SCHMIDT = True`` below also
    delivers ``schmidt``, the normalized singular-value list of every bond — it
    is computed on demand and its cost is charged to your wall-clock budget.

    ``FIXED_2TDVP`` always performs the two-site update and truncates to
    ``chi_max``. ``DYNAMIC_TDVP`` performs it only where the algebraic rank
    bound already fits under ``chi_max`` (then no truncation is possible at all)
    and otherwise falls back to a one-site update plus a bond backstep, never
    forming the two-site tensor.

The starter below is a deliberately plain, fully legal schedule.
"""

WANT_SWEEP_SCHMIDT = False


def plan_macro(ctx):
    """Static first-order schedule; direction alternates with macro parity."""
    return {
        "use_sampling": False,
        "direction": "LR_FIRST" if ctx["macro_index"] % 2 == 0 else "RL_FIRST",
        "primary_order": "CDS",
        "transient_order": "CDS",
        "coupling": "INDEPENDENT",
    }


def choose_updater(stats):
    """Always take the capped two-site update."""
    return "FIXED_2TDVP"
