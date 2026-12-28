"""MOTPE short-budget OpenROAD reference using official Optuna 4.5.0.

Uses the paper's asynchronous parameter-wise Parzen selection with the public
task's typed domain, paid default, and a finite internal failure penalty.
The broker alone owns physical feasibility, measurements and scored hypervolume.
See README.md for the paper/code provenance and explicit task adaptations.
"""

import json
import math
import os
import tempfile
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from typing import Protocol

import optuna
from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.trial import Trial, TrialState

ParameterValue = bool | int | float
FlowConfig = dict[str, ParameterValue]
Record = dict[str, object]
OBJECTIVES = ("delay_ns", "power_mw", "area_um2")


class Evaluator(Protocol):
    domain: dict[str, object]
    limits: dict[str, int | float]
    seed: int
    workdir: Path
    baseline: dict[str, float]

    def remaining(self) -> dict[str, int | float]: ...

    def evaluate(self, configs: list[FlowConfig], fidelity: str) -> list[str]: ...

    def wait(self, job_ids: list[str] | None = None) -> list[Record]: ...


@dataclass(frozen=True)
class Settings:
    n_startup_trials: int = 4
    n_ei_candidates: int = 24
    failure_penalty: float = 300.0
    max_pending: int | None = None
    max_duplicate_attempts: int = 64
    include_default: bool = True

    def __post_init__(self) -> None:
        for name in ("n_startup_trials", "n_ei_candidates", "max_pending", "max_duplicate_attempts"):
            value = getattr(self, name)
            if name == "max_pending" and value is None:
                continue
            minimum = 2 if name == "n_startup_trials" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (isinstance(self.failure_penalty, bool)
                or not isinstance(self.failure_penalty, (int, float))
                or not math.isfinite(self.failure_penalty) or self.failure_penalty <= 150):
            raise ValueError("failure_penalty must be a finite number greater than 150")
        if type(self.include_default) is not bool:
            raise TypeError("include_default must be a boolean")


def canonical_config(
    config: FlowConfig, distributions: dict[str, BaseDistribution]
) -> FlowConfig:
    """Normalize the public parameter grid before spending an evaluation."""
    if config.keys() != distributions.keys():
        raise ValueError("configuration must contain exactly the published parameters")
    canonical: FlowConfig = {}
    for name, distribution in distributions.items():
        value = config[name]
        if isinstance(distribution, CategoricalDistribution):
            if type(value) is not bool:
                raise TypeError(f"{name} must be a boolean")
            canonical[name] = value
        elif isinstance(distribution, IntDistribution):
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
            if not distribution.low <= value <= distribution.high:
                raise ValueError(f"{name} is outside its domain")
            if (value - distribution.low) % distribution.step:
                raise ValueError(f"{name} is outside its integer grid")
            canonical[name] = value
        elif isinstance(distribution, FloatDistribution):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            low = Decimal(str(distribution.low))
            high = Decimal(str(distribution.high))
            number = Decimal(str(value))
            if not low <= number <= high:
                raise ValueError(f"{name} is outside its domain")
            step = Decimal(str(distribution.step))
            index = ((number - low) / step).to_integral_value(rounding=ROUND_HALF_EVEN)
            canonical[name] = float(low + index * step)
        else:
            raise TypeError(f"unsupported distribution for {name}")
    return canonical


def read_distributions(
    domain: dict[str, object],
) -> tuple[dict[str, BaseDistribution], FlowConfig]:
    """Translate the published domain into inclusive Optuna distributions."""
    if domain.get("schema_version") != 1:
        raise ValueError("unsupported parameter domain schema")
    parameters = domain.get("parameters")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("parameter domain must contain a nonempty parameters mapping")
    distributions: dict[str, BaseDistribution] = {}
    defaults: FlowConfig = {}
    for name, spec in parameters.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            raise TypeError("parameter names and specifications are malformed")
        kind = spec["type"]
        if kind == "boolean":
            distributions[name] = CategoricalDistribution((False, True))
        elif kind == "integer":
            distributions[name] = IntDistribution(
                int(spec["min"]), int(spec["max"]), step=int(spec["step"])
            )
        elif kind == "float":
            distributions[name] = FloatDistribution(
                float(spec["min"]), float(spec["max"]), step=float(spec["step"])
            )
        else:
            raise ValueError(f"unsupported parameter type for {name}: {kind}")
        defaults[name] = spec["default"]
    return distributions, canonical_config(defaults, distributions)


def configuration_key(config: FlowConfig) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)


def objective_values(record: Record) -> tuple[float, float, float] | None:
    """Read only valid full-flow measurements; failures have no objective vector."""
    if record.get("status") != "ok":
        return None
    if record.get("fidelity") != "post_route":
        raise ValueError("the full-flow study received a low-fidelity observation")
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("successful evaluation has no metric mapping")
    values = tuple(float(metrics[name]) for name in OBJECTIVES)
    if len(values) != 3 or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("physical objectives must be finite and positive")
    return values


def save_search_state(
    path: Path, study: optuna.Study, records: list[Record], pending: dict[str, Trial], reason: str
) -> None:
    """Keep the complete observed archive and a readable optimizer snapshot."""
    state = {
        "schema_version": 1,
        "optimizer": "optuna_motpe_short",
        "optuna_version": optuna.__version__,
        "objectives": list(OBJECTIVES),
        "directions": ["minimize"] * 3,
        "stop_reason": reason,
        "observations": records,
        "pending_job_ids": list(pending),
        "pareto_trial_numbers": [trial.number for trial in study.best_trials],
        "trials": [
            {
                "number": trial.number,
                "state": trial.state.name,
                "params": trial.params,
                "values": trial.values,
                "attributes": trial.user_attrs,
                "system_attrs": trial.system_attrs,
            }
            for trial in study.trials
        ],
    }
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as output:
            temporary = output.name
            json.dump(state, output, indent=2, allow_nan=False)
            output.write("\n")
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def tune(config: dict, evaluator: Evaluator) -> None:
    """Run asynchronous ask/tell search until the shared evaluator budget ends.

    Method settings come from config.yaml. The evaluator supplies the seed,
    parameter domain, admission limits and an isolated writable workdir. Only
    post-route trials train this reference; the shared grt endpoint is unused.
    """
    settings = Settings(**config)
    concurrency = evaluator.limits["concurrency"]
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("evaluator concurrency must be a positive integer")
    max_pending = concurrency if settings.max_pending is None else min(settings.max_pending, concurrency)
    distributions, defaults = read_distributions(evaluator.domain)
    normalizers = tuple(float(evaluator.baseline[name]) for name in OBJECTIVES)
    if any(not math.isfinite(value) or value <= 0 for value in normalizers):
        raise ValueError("MOTPE requires the measured positive physical baseline")
    sampler = optuna.samplers.TPESampler(
        n_startup_trials=settings.n_startup_trials,
        n_ei_candidates=settings.n_ei_candidates,
        multivariate=False, group=False, constant_liar=False, seed=evaluator.seed,
    )
    study = optuna.create_study(directions=["minimize"] * 3, sampler=sampler)
    if settings.include_default:
        study.enqueue_trial(defaults)
    evaluator.workdir.mkdir(parents=True, exist_ok=True)
    state_path = evaluator.workdir / "search_state.json"
    pending: dict[str, Trial] = {}
    seen: set[str] = set()
    records: list[Record] = []
    reason = "budget_exhausted"
    duplicate_attempts = 0
    try:
        while True:
            remaining = evaluator.remaining()
            while (
                remaining["wall_sec"] > 0
                and remaining["post_route"] > 0
                and remaining["slots"] > 0
                and len(pending) < max_pending
                and duplicate_attempts < settings.max_duplicate_attempts
            ):
                trial = study.ask(distributions)
                # Finite failure observations count toward Optuna's startup threshold;
                # duplicate/admission rejections stay FAIL and are not model observations.
                modeled = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))
                trial.set_user_attr("modeled_observations_before", modeled)
                parameters = canonical_config(trial.params, distributions)
                key = configuration_key(parameters)
                if key in seen:
                    trial.set_user_attr("rejection", "duplicate_configuration")
                    study.tell(trial, state=TrialState.FAIL)
                    duplicate_attempts += 1
                    remaining = evaluator.remaining()
                    continue
                job_ids = evaluator.evaluate([parameters], fidelity="post_route")
                if not job_ids:
                    trial.set_user_attr("rejection", "admission_closed")
                    study.tell(trial, state=TrialState.FAIL)
                    break
                if len(job_ids) != 1 or job_ids[0] in pending:
                    raise RuntimeError("evaluator returned inconsistent admission IDs")
                job_id = job_ids[0]
                trial.set_user_attr("job_id", job_id)
                pending[job_id] = trial
                seen.add(key)
                duplicate_attempts = 0
                remaining = evaluator.remaining()
            save_search_state(state_path, study, records, pending, "running")
            if not pending:
                if duplicate_attempts >= settings.max_duplicate_attempts:
                    reason = "duplicate_limit"
                break
            completed = evaluator.wait(list(pending))
            if not completed:
                reason = "evaluator_stopped"
                break
            for record in completed:
                job_id = record.get("job_id")
                if not isinstance(job_id, str) or job_id not in pending:
                    raise RuntimeError("evaluator returned an unknown or repeated job")
                trial = pending.pop(job_id)
                values = objective_values(record)
                trial.set_user_attr("evaluation_status", record["status"])
                if values is None:
                    modeled_values = (settings.failure_penalty,) * 3
                else:
                    modeled_values = tuple(100.0 * value / base
                                           for value, base in zip(values, normalizers))
                # These are optimizer targets, not synthetic physical records. The
                # authoritative ledger keeps failed metrics null and excludes them.
                study.tell(trial, modeled_values)
                records.append(record)
            duplicate_attempts = 0
    except BaseException as exc:
        reason = f"error:{type(exc).__name__}"
        raise
    finally:
        save_search_state(state_path, study, records, pending, reason)
