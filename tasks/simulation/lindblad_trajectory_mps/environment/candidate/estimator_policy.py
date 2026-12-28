"""EDITABLE — how each decision's outcome enters the estimate.

``choose_estimator(stats) -> EstimatorPlan``
    Called once per decision scope, before any of the 128 identities draws, and
    the returned plan is applied to all of them. ``stats`` carries ``stage``,
    ``macro_index``, ``n_handles`` (the number of requested observables),
    ``n_identities`` and the 128-path ``running_mean`` / ``running_var`` of the
    *previous* observed endpoint. It never carries the current draw or its
    outcome, and it never carries the realised random decisions --
    ``running_var`` is the statistic for sizing a control variate.

Return one of::

    {"kind": "MEAN"}
    {"kind": "MARTINGALE_CV", "beta": [one finite value per handle, |b| <= 10]}
    {"kind": "RAO_BLACKWELL_CHANNEL"}

``MARTINGALE_CV`` adds ``beta_o * (I - p)`` to observable ``o``, where ``I`` is
the decision's event indicator and ``p`` its exact event probability. Because
``beta`` is frozen before the draw and ``E[I - p] = 0``, the correction is
mean-zero by construction: it can only move variance, never the expectation.
Contributions from the initialisation and persistent scopes accumulate for all
later output points; a transient scope's contribution applies to its own
endpoint only, since that branch is destroyed.

Mean-zero is a statement about the *expectation*, not about any one run. The
accumulated correction is a random walk over the run's decisions, and it is
added to the expectation you report, which must stay inside
``[-1-1e-6, 1+1e-6]`` -- a single observable outside that range on a single
scored output point makes the WHOLE submission invalid (`E = 1`), not just that
case or that point.

The trap is **saturated handles**. A one-site Pauli expectation is bounded by 1,
and under some initial conditions a handle sits very close to that bound for
much of the window -- headroom of order 1e-3, against a correction whose typical
step is ``|beta| * sqrt(p / n_identities)``. On such a handle almost any nonzero
``beta`` overflows, and it overflows in the direction the bound is on, so it is
not rare. The ``|b| <= 10`` cap is a schema bound, not a safe one.

So: size ``beta`` per handle from that handle's own observed variance and its
distance from +-1, not from the cap; consider zero on handles near saturation,
where a control variate has little variance to remove anyway; and note the
weaker the noise, the rarer the jumps, so a ``beta`` tuned on frequent-jump
cases is applied where decisions are few and the walk is coarser.

``RAO_BLACKWELL_CHANNEL`` is legal only on the terminal ``S`` of a requested
transient branch — that is, with ``use_sampling`` true and a
``transient_order`` ending in ``S``. Instead of sampling that decision, the
worker replaces the observed vector by the exact conditional average
``sum_a p_a Y_a`` over the frozen channel law. It still consumes and discards
the reserved triple and creates no new trajectory, but it evaluates one
observation per channel outcome, and that cost is charged to your wall clock.

The starter takes the plain sample mean everywhere.
"""


def choose_estimator(stats):
    return {"kind": "MEAN"}
