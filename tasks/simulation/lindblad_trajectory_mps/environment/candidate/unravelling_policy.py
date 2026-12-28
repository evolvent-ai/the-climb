"""EDITABLE — which unravelling each site uses.

``choose_unravelling(stats) -> UnravellingPlan``
    Called once per (identity, site, scope), before the first ``D`` or ``S`` of
    that scope. ``stats`` carries ``slot``, ``stage`` (``"init"``, ``"primary"``
    or ``"transient"``), ``macro_index``, ``site`` and ``channels`` — the site's
    existing channels in the canonical order ``minus, plus, x, y, z``.

Return either::

    {"kind": "HADAMARD_FIRST2"}
    {"kind": "CHANNELWISE", "ids": [one id per existing channel, in order]}

``HADAMARD_FIRST2`` mixes the site's first two existing collapse vectors with a
fixed 2x2 Hadamard unitary and leaves the rest ``STD``; it needs at least two
channels. ``CHANNELWISE`` must be exhaustive and non-repeating — exactly one id
per existing channel, in the canonical order. Legal ids:

``STD``
    the declared collapse operator ``sqrt(gamma) O``.
``PAULI_PROJECTOR_a`` (only on the matching channel ``a`` in x, y, z)
    the two projectors ``(I +- sigma_a)/2``, each at rate ``2*gamma``.
``ANALOG_TP_PI4_a`` (only on the matching channel ``a`` in x, y, z)
    the two-point unitary mixture ``sqrt(gamma) (I +- i sigma_a)/sqrt(2)``.

Every admitted plan leaves the one-site Lindblad generator exactly invariant —
the worker rebuilds the 4x4 dissipator from your plan and rejects it above 1e-12
relative error — so the plan may be chosen adaptively without biasing anything.
What it does change is the jump statistics, and therefore the variance and the
entanglement each trajectory carries.

The starter keeps every channel on its declared operator.
"""


def choose_unravelling(stats):
    return {"kind": "CHANNELWISE", "ids": ["STD"] * len(stats["channels"])}
