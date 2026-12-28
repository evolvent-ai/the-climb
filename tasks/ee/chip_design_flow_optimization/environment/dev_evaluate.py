#!/usr/bin/env python3
"""Run a short, fully observable developer experiment on the fixed physical flow.

This is the detailed development path, not an official loop-test or ladder result.
It uses the same public EDA broker, canonical parameter domain and physical
evaluator as official execution. Scientific settings come from the read-only
image, while the developer chooses the short experiment's resource limits.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.machinery
import importlib.util
import json
import signal
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import FrameType, ModuleType

APP_DIR = Path(__file__).resolve().parent
PUBLIC_EVALUATOR = Path("/opt/flow/dev_evaluator")
AUTOTUNER_SOURCE = APP_DIR / "OpenROAD-flow-scripts/tools/AutoTuner/src"


def load_physics(root: Path) -> tuple[ModuleType, ModuleType, ModuleType, ModuleType]:
    """Import one absolute public module tree, including its relative imports."""
    name = "flow_physics"
    spec = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    spec.submodule_search_locations = [str(root / "pipeline")]
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    return tuple(
        importlib.import_module(f"{name}.{module}")
        for module in ("domain", "metrics", "eda_flow", "eda_broker")
    )


class LocalEvaluator:
    """Thin synchronous client for the same asynchronous admission protocol."""

    def __init__(self, broker, workdir: Path, source_dir: Path):
        self._broker = broker
        self._request_id = 0
        self.domain = broker.domain
        self.baseline = broker.baseline
        self.seed = broker.limits.seed
        self.limits = asdict(broker.limits)
        self.workdir = workdir
        self.source_dir = source_dir

    def _request(self, op: str, **fields) -> dict:
        self._request_id += 1
        response = self._broker.handle(
            {"op": op, "request_id": self._request_id, **fields}
        )
        while response is None:
            time.sleep(0.02)
            response = self._broker.wait_reply()
        return response

    def evaluate(self, configs: list[dict], fidelity: str = "post_route") -> list[str]:
        return self._request("evaluate", configs=configs, fidelity=fidelity)["job_ids"]

    def wait(self, job_ids: list[str] | None = None) -> list[dict]:
        return self._request("wait", job_ids=job_ids)["records"]

    def remaining(self) -> dict:
        return self._request("wait", job_ids=[])["remaining"]


def run_one(evaluator: LocalEvaluator, configuration: dict, fidelity: str) -> None:
    job_ids = evaluator.evaluate([configuration], fidelity)
    if not job_ids:
        raise RuntimeError("no candidate was admitted before the experiment limit")
    while job_ids:
        completed = evaluator.wait(job_ids)
        finished = {record["job_id"] for record in completed}
        job_ids = [job_id for job_id in job_ids if job_id not in finished]


def run_tuner(evaluator: LocalEvaluator, configuration_path: Path) -> None:
    import yaml

    config = yaml.safe_load(configuration_path.read_text())
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise TypeError("method configuration must be a YAML mapping")
    sys.path.insert(0, str(AUTOTUNER_SOURCE))
    sys.path.insert(0, str(APP_DIR))
    implementation = importlib.import_module("autotuner.flow_tuner")
    implementation.tune(config, evaluator)


def write_summary(
    output: Path, broker, metrics, error: str | None, *, deadline_reached: bool = False,
) -> dict:
    """Save feedback from the physical broker, never a candidate-reported score."""
    records = broker.records()
    if error is None and any(record["status"] == "evaluator_error" for record in records):
        error = "trusted evaluator infrastructure failed during final job collection"
    summary = {
        "schema_version": 1,
        "purpose": "developer_feedback",
        "error": error,
        "deadline_reached": deadline_reached,
        "wall_sec": time.monotonic() - broker.started_at,
        "limits": asdict(broker.limits),
        "calls": broker.counts(),
        "statuses": dict(Counter(record["status"] for record in records)),
        "baseline_available": bool(broker.baseline),
        "normalized_metrics": metrics.summarize_archive(records, broker.baseline)
        if broker.baseline and error is None
        else None,
        "records": records,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    modes = result.add_subparsers(dest="mode", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--output", type=Path,
        help="new directory outside the source tree for all detailed traces (default: /tmp/openroad-dev-*)",
    )
    shared.add_argument("--per-job-sec", type=float, default=1800)
    shared.add_argument("--max-post-route", type=int, default=8)
    shared.add_argument("--max-grt", type=int, default=16)
    shared.add_argument("--seed", type=int, default=0)
    one = modes.add_parser("one", parents=[shared], help="measure one candidate")
    one.add_argument("--wall-sec", type=float, default=2100)
    one.add_argument("--jobs", type=int, default=1)
    one.add_argument("--candidate", type=Path, help="JSON flow configuration; omitted keys use defaults")
    one.add_argument("--fidelity", choices=("grt", "post_route"), default="post_route")
    tuner = modes.add_parser("tune", parents=[shared], help="run the editable tuner")
    tuner.add_argument("--wall-sec", type=float, default=3600)
    tuner.add_argument("--jobs", type=int, default=4)
    tuner.add_argument("--config", type=Path, default=APP_DIR / "config.yaml")
    return result


class DeveloperBudgetExhausted(BaseException):
    """End the search even when tuner code catches ordinary exceptions."""


def deadline_expired(signum: int, frame: FrameType | None) -> None:
    raise DeveloperBudgetExhausted


def create_output_directory(requested: Path | None) -> Path:
    """Create external trace storage; raw flow links cannot be submitted as source."""
    output = (requested if requested is not None else Path("/tmp")).resolve()
    if output.is_relative_to(APP_DIR.resolve()):
        raise ValueError(
            f"developer traces must be outside the source tree {APP_DIR}; "
            "omit --output or select a new /tmp/... directory"
        )
    if requested is None:
        return Path(tempfile.mkdtemp(prefix="openroad-dev-", dir=output))
    if requested.is_symlink():
        raise FileExistsError(f"developer output already exists: {requested}")
    output.mkdir(parents=True, exist_ok=False)
    return output


def run(args: argparse.Namespace) -> int:
    started_at = time.monotonic()
    output = create_output_directory(args.output)
    print(f"Developer experiment traces: {output}", file=sys.stderr)
    domain_module, metrics, flow, broker_module = load_physics(PUBLIC_EVALUATOR)
    domain = domain_module.load_domain()
    settings = domain_module.strict_json_loads(
        (PUBLIC_EVALUATOR / "evaluation_config.json").read_bytes()
    )
    if not isinstance(settings, dict) or settings.get("schema_version") != 1:
        raise ValueError("unsupported public evaluation settings")
    baseline = settings.get("baseline") if settings.get("measurement_ready") is True else None
    if baseline is not None:
        metrics.normalize_metrics(baseline, baseline)
    else:
        print(
            "Baseline unavailable: retaining raw physical PPA only. Normalized HV is "
            "unavailable; methods that require a measured baseline cannot run yet.",
            file=sys.stderr,
        )
    limits = broker_module.SearchLimits(
        wall_sec=args.wall_sec,
        per_job_sec=args.per_job_sec,
        concurrency=args.jobs,
        max_grt=args.max_grt,
        max_post_route=args.max_post_route,
        seed=args.seed,
    )
    evaluator_config = flow.config_from_mapping(settings["evaluator"], domain=domain)
    runtime = importlib.import_module(f"{flow.__package__}.runtime_identity")
    runtime.verify_physical_runtime(
        evaluator_config,
        deadline=min(time.monotonic() + 30, started_at + limits.wall_sec - limits.cleanup_sec),
    )
    broker = broker_module.EdaBroker(
        domain=domain,
        baseline=baseline or {},
        evaluator_config=evaluator_config,
        limits=limits,
        work_dir=output / "jobs",
        started_at=started_at,
    )
    evaluator = LocalEvaluator(broker, output, APP_DIR)
    error = None
    deadline_reached = False
    previous_alarm = signal.signal(signal.SIGALRM, deadline_expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, max(0.001, broker.deadline - time.monotonic()))
        if args.mode == "one":
            candidate = (
                domain_module.strict_json_loads(args.candidate.read_bytes())
                if args.candidate is not None
                else {}
            )
            run_one(evaluator, candidate, args.fidelity)
        else:
            run_tuner(evaluator, args.config)
    except DeveloperBudgetExhausted:
        deadline_reached = True
        print("Developer search budget exhausted; retaining completed observations.", file=sys.stderr)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"Developer experiment failed: {error}", file=sys.stderr)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_alarm)
        broker.close()
        summary = write_summary(output, broker, metrics, error, deadline_reached=deadline_reached)
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))
    if summary["error"]:
        return 2
    return int(args.mode == "one" and not any(record["status"] == "ok" for record in broker.records()))


def main() -> int:
    args = parser().parse_args()
    try:
        return run(args)
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
        print(f"Cannot start developer experiment: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
