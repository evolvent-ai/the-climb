"""Trusted composition of candidate execution, KKT verification, and scoring."""

from __future__ import annotations

from scientific_domains import scientific_domain
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any

from kkt_verifier import KKTResult, certified, verify_kkt
from lp_protocol import INPUT_MAGIC, OUTPUT_MAGIC, LPInput
from run_candidate import run_candidate
from scoring import TARGETS, attempt_score, instance_score, target_scores


@dataclass(frozen=True)
class AttemptEvaluation:
    target: float
    wall_cap_seconds: float
    algorithm_seed: int
    run_status: str
    elapsed_seconds: float
    returncode: int | None
    certificate_passed: bool
    score: float
    diagnostic_status: int | None
    kkt: KKTResult | None
    error: str
    repetition: int = 0

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["kkt"] = None if self.kkt is None else self.kkt.to_dict()
        return result


@dataclass(frozen=True)
class CaseEvaluation:
    track: str
    profile: str
    instance_sha256: str
    attempts: tuple[AttemptEvaluation, ...]
    score: float

    def to_dict(self) -> dict[str, Any]:
        attempts = [attempt.to_dict() for attempt in self.attempts]
        return {
            "track": self.track,
            "profile": self.profile,
            "instance_sha256": self.instance_sha256,
            "attempts": attempts,
            "attempt_scores": {str(target): score for target, score in target_scores(attempts).items()},
            "score": self.score,
        }


def evaluate_attempt(
    binary: Path,
    instance: LPInput,
    *,
    target: float,
    wall_cap_seconds: float,
    algorithm_seed: int,
    repetition: int = 0,
    drop_privileges: bool = True,
    candidate_exec_path: Path | None = None,
    runtime_dir: Path | None = None,
    venv_dir: Path | None = None,
    input_magic: bytes = INPUT_MAGIC,
    output_magic: bytes = OUTPUT_MAGIC,
) -> AttemptEvaluation:
    """Run one fresh process and trust only its parsed primal/dual arrays."""

    run = run_candidate(
        binary,
        instance,
        target=target,
        wall_cap_seconds=wall_cap_seconds,
        algorithm_seed=algorithm_seed,
        drop_privileges=drop_privileges,
        candidate_exec_path=candidate_exec_path,
        runtime_dir=runtime_dir,
        venv_dir=venv_dir,
        input_magic=input_magic,
        output_magic=output_magic,
    )
    if run.status != "ok" or run.output is None:
        return AttemptEvaluation(
            repetition=repetition,
            target=float(target),
            wall_cap_seconds=float(wall_cap_seconds),
            algorithm_seed=int(algorithm_seed),
            run_status=run.status,
            elapsed_seconds=run.elapsed_seconds,
            returncode=run.returncode,
            certificate_passed=False,
            score=0.0,
            diagnostic_status=None,
            kkt=None,
            error=run.error,
        )

    try:
        kkt = verify_kkt(
            instance.matrix,
            instance.objective,
            instance.constraint_lower,
            instance.constraint_upper,
            instance.variable_lower,
            instance.variable_upper,
            run.output.primal,
            run.output.dual,
            run.output.reduced_cost,
        )
        passed = certified(kkt, target)
        error = "" if passed else f"KKT error {kkt.error:.17g} exceeds target {target:.17g}"
    except (ArithmeticError, TypeError, ValueError) as exc:
        kkt = None
        passed = False
        error = f"KKT verification failed: {exc}"
    return AttemptEvaluation(
        repetition=repetition,
        target=float(target),
        wall_cap_seconds=float(wall_cap_seconds),
        algorithm_seed=int(algorithm_seed),
        run_status=run.status,
        elapsed_seconds=run.elapsed_seconds,
        returncode=run.returncode,
        certificate_passed=passed,
        score=attempt_score(
            run.elapsed_seconds,
            wall_cap_seconds,
            certificate_passed=passed,
        ),
        diagnostic_status=run.output.diagnostic_status,
        kkt=kkt,
        error=error,
    )


def evaluate_case(
    binary: Path,
    instance: LPInput,
    *,
    track: str,
    profile: str,
    instance_sha256: str,
    wall_cap_seconds: float,
    algorithm_seed: int,
    timing_repetitions: int = 1,
    drop_privileges: bool = True,
    candidate_exec_path: Path | None = None,
    runtime_dir: Path | None = None,
    venv_dir: Path | None = None,
) -> CaseEvaluation:
    """Repeat each frozen target in fresh processes with the same algorithm seed."""

    if type(timing_repetitions) is not int or timing_repetitions not in (1, 2):
        raise ValueError("timing repetitions must be one or two")
    if track not in ("real", "fresh"):
        raise ValueError("track must be real or fresh")
    if not profile:
        raise ValueError("profile must be nonempty")
    if len(instance_sha256) != 64 or any(c not in "0123456789abcdef" for c in instance_sha256):
        raise ValueError("instance_sha256 must be lowercase hexadecimal")
    attempts = tuple(
        evaluate_attempt(
            binary,
            instance,
            target=target,
            repetition=repetition,
            wall_cap_seconds=wall_cap_seconds,
            algorithm_seed=int.from_bytes(hashlib.blake2b(
                f"{algorithm_seed}:{target:.0e}".encode(), digest_size=8,
                person=scientific_domain("target_seed"),
            ).digest(), "big"),
            drop_privileges=drop_privileges,
            candidate_exec_path=candidate_exec_path,
            runtime_dir=runtime_dir,
            venv_dir=venv_dir,
        )
        for target in TARGETS
        for repetition in range(timing_repetitions)
    )
    scores = target_scores({"target": attempt.target, "score": attempt.score} for attempt in attempts)
    return CaseEvaluation(
        track=track,
        profile=profile,
        instance_sha256=instance_sha256,
        attempts=attempts,
        score=instance_score(scores),
    )
