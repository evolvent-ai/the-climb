"""Pure operational-threshold contract for stochastic ladder rungs.


ONE protocol is legal at a time and it is named, not implied. ``CLEAR_PROTOCOL``
is the single string that every other artefact must agree with:
``tests/ladder/spec.json#clear_protocol``, every ``tests/ladder/l*/meta.yaml``
``score.clear_protocol``, and the ``protocol`` field inside the rung signature
built by ``sign_record.py``. Before 2026-08-13 the spec said ``normal-q90-v1``
while the signatures said ``six-case-panel-v2-q90-clear`` and nothing compared
them; ``validate_score`` now refuses a rung whose protocol, label count or
quantile disagrees with the spec the verifier is running under, so the two
cannot drift apart again silently.
"""

from __future__ import annotations

import math


# Q95 at K = 50 -- see solution/reference.md section 15. The predeclared error
# contract is: a rung clears itself with probability 95%, and the adjacent
# weaker rung clears it with probability at most 1%. For the 2026-08 L2/L3 pair
# that needs K >= 44 (calibrate.py minimum_labels; 42.13 without the 1/N term
# below); K = 50 was fixed before any result was read against it.
#
# A scored K-panel mean and the N-label signed mean are independent draws of
# one policy, so their difference has sd * sqrt(1/K + 1/N). The target puts the
# q95 point of that difference above the signed mean; signing and scoring
# together then clear an equivalent policy with probability 95%. Without the
# 1/N term (v1) that probability was Phi(1.6449 / sqrt(1 + K/N)) = 93.95% at
# K = 50, N = 400.
Q95_Z = 1.6448536269514722
CLEAR_QUANTILE = 0.95
CLEAR_PROTOCOL = "fifty-panel-v2-q95-clear"
TARGET_ABS_TOL = 5e-12

# Retired protocol identifiers. Kept so a stale artefact fails with a message
# that names what it is, instead of a bare mismatch.
RETIRED_PROTOCOLS = {
    "normal-q90-v1": "spec identifier for the six-panel q90 contract",
    "six-case-panel-v2-q90-clear": "signature identifier for the same contract",
    "fifty-panel-v1-q95-clear": "target omitted the signed mean's own "
                                "uncertainty (self-clear 93.95%, not 95%)",
}


def clear_target(value, sd, score_labels, clear_quantile, signing_labels):
    """Return the frozen q95 threshold for a K-panel mean.

    ``value`` and ``sd`` are the rung's signed mean and single-panel sd over
    ``signing_labels`` (N) labels; ``score_labels`` (K) is the verifier's
    sample size.
    """
    value = float(value)
    sd = float(sd)
    score_labels = int(score_labels)
    signing_labels = int(signing_labels)
    clear_quantile = float(clear_quantile)
    if clear_quantile != CLEAR_QUANTILE:
        raise ValueError("only the frozen q95 clear contract is supported")
    if not math.isfinite(value) or not math.isfinite(sd):
        raise ValueError("value and sd must be finite")
    if sd < 0.0:
        raise ValueError("sd must be non-negative")
    if score_labels <= 0:
        raise ValueError("score_labels must be positive")
    if signing_labels <= 0:
        raise ValueError("signing_labels must be positive")
    return value + Q95_Z * sd * math.sqrt(1.0 / score_labels
                                          + 1.0 / signing_labels)


def tie_tolerance(single_panel_sd, score_labels):
    """Adjacent-rung separation floor: one sd of the mean actually compared."""
    single_panel_sd = float(single_panel_sd)
    score_labels = int(score_labels)
    if not math.isfinite(single_panel_sd) or single_panel_sd < 0.0:
        raise ValueError("single_panel_sd must be finite and non-negative")
    if score_labels <= 0:
        raise ValueError("score_labels must be positive")
    return single_panel_sd / math.sqrt(score_labels)


def validate_protocol(protocol):
    """Reject any clear-protocol identifier but the one frozen here."""
    protocol = str(protocol)
    if protocol == CLEAR_PROTOCOL:
        return True
    retired = RETIRED_PROTOCOLS.get(protocol)
    if retired is not None:
        raise ValueError(
            f"clear protocol {protocol!r} is retired ({retired}); the frozen "
            f"contract is {CLEAR_PROTOCOL!r}")
    raise ValueError(
        f"unknown clear protocol {protocol!r}; the frozen contract is "
        f"{CLEAR_PROTOCOL!r}")


def validate_score(score, score_labels, clear_quantile, clear_protocol, *,
                   abs_tol=TARGET_ABS_TOL):
    """Reject a rung whose operational threshold is missing, non-derived, or
    bound to a different protocol than the one the verifier is running under.

    ``score_labels``/``clear_quantile``/``clear_protocol`` are the values read
    from ``tests/ladder/spec.json``; the rung must carry its own copy of each
    and they must agree. That is the check whose absence let the spec and the
    signatures name two different protocols. The signing label count N is the
    rung's own ``measured.n_seeds``.
    """
    for field in ("clear_target", "score_labels", "clear_quantile",
                  "clear_protocol"):
        if field not in score:
            raise ValueError(f"{field} is required on a signed rung score")
    validate_protocol(clear_protocol)
    if str(score["clear_protocol"]) != str(clear_protocol):
        raise ValueError(
            f"rung clear_protocol {score['clear_protocol']!r} does not match "
            f"the spec's {clear_protocol!r}")
    if int(score["score_labels"]) != int(score_labels):
        raise ValueError(
            f"rung score_labels {score['score_labels']!r} does not match the "
            f"spec's {int(score_labels)}")
    if float(score["clear_quantile"]) != float(clear_quantile):
        raise ValueError(
            f"rung clear_quantile {score['clear_quantile']!r} does not match "
            f"the spec's {float(clear_quantile)}")
    measured = score.get("measured")
    if not isinstance(measured, dict) or not {"n_seeds", "sd"} <= set(measured):
        raise ValueError("measured.n_seeds (the signing label count) and "
                         "measured.sd are required on a signed rung score")
    expected = clear_target(
        score["value"], measured["sd"], score_labels, clear_quantile,
        measured["n_seeds"]
    )
    supplied = float(score["clear_target"])
    if not math.isfinite(supplied) or abs(supplied - expected) > float(abs_tol):
        raise ValueError("clear_target does not match the frozen q95 contract")
    return True
