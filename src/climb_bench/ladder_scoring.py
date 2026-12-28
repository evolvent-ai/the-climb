"""Final LADDER scoring shared by the CLI and the isolated task graders."""

from __future__ import annotations

import math

if __package__:
    from .clear_policy import LEVELS, POLICY_SHA256, POLICY_VERSION, evaluate_strict_clear
else:  # Standalone installation in /opt/task_infra.
    from clear_policy import LEVELS, POLICY_SHA256, POLICY_VERSION, evaluate_strict_clear


def horizon_index(candidate, reference, ceiling, gamma, *, cleared: bool) -> float:
    """Fraction of the L3-to-L4 gap closed, for either metric direction."""
    if not cleared or ceiling is None or not math.isfinite(ceiling):
        return 0.0
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("The horizon exponent must be finite and positive")
    gap = ceiling - reference
    if not gap:
        return 0.0
    return min(1.0, max(0.0, (candidate - reference) / gap)) ** gamma


def score_ladder(
    task: str,
    candidate: float | None,
    references: tuple[float | None, float | None, float | None],
    *,
    valid: bool,
    eligible: bool | tuple[bool, bool, bool],
    ceiling: float | None,
    gamma: float = 1.0,
    progress: float | None = None,
) -> dict:
    """Score the original measurements after the task's validity checks.

    A task may interpolate its continuous training reward between anchors.
    Discrete tasks receive one point per cleared level. Only the measured
    candidate and the eligible references determine the three clear flags.
    """
    if isinstance(eligible, bool):
        eligible = (eligible,) * len(LEVELS)
    result = evaluate_strict_clear(
        task, candidate, dict(zip(LEVELS, references, strict=True)),
        valid=valid, eligible=dict(zip(LEVELS, eligible, strict=True)),
    )
    snapshot = result["clear_snapshot"]
    horizon = horizon_index(
        snapshot["candidate"], snapshot["references"]["l3"]["reference"],
        ceiling, gamma, cleared=bool(result["l3_clear"]),
    )
    if not snapshot["valid"] or snapshot["candidate"] is None or not any(eligible):
        progress = 0.0
    elif progress is None:
        progress = float(sum(result[level + "_clear"] for level in LEVELS))
    if not 0.0 <= progress <= 3.0:
        raise ValueError("Ladder progress must lie in [0, 3]")
    return {
        **result,
        "ladder_progress": progress,
        "horizon_index": horizon,
        "reward": progress + horizon,
    }


def score_detail(detail: dict, diagnostics: dict | None = None) -> dict:
    """Keep the decision inputs when a task filters its public diagnostics."""
    output = dict(detail if diagnostics is None else diagnostics)
    if "clear_snapshot" in detail:
        output["clear_snapshot"] = detail["clear_snapshot"]
    output["clear_policy"] = POLICY_VERSION
    output["clear_policy_sha256"] = POLICY_SHA256
    return output
