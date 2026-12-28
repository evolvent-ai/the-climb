"""One complete source-search-score path shared by feedback and final verification."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .domain import canonicalize, configuration_key, load_domain
from .eda_flow import VALID_PROFILES, EvaluationFailure, config_from_mapping
from .metrics import normalize_metrics, summarize_archive
from .runtime_identity import verify_physical_runtime
from .step_2_runner import SearchLimits, run_submission

SCORE_KEYS = (
    "valid", "hypervolume", "hv_delay_power", "hv_delay_area", "hv_power_area",
    "hv_at_25pct", "hv_at_50pct", "hv_at_75pct", "pareto_size", "valid_post_route",
    "grt_calls", "post_route_calls", "failed_calls", "timeout_calls", "cache_hits", "wall_sec",
)


def empty_scores(wall_sec: float = 0.0) -> dict[str, float]:
    scores = dict.fromkeys(SCORE_KEYS, 0.0)
    scores["wall_sec"] = wall_sec
    return scores


def _digest_files(root: Path, paths: list[Path]) -> dict[str, str]:
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def _digest_document(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def resolve_profile_settings(settings: dict, profile: str = "feedback") -> dict:
    """Resolve profile-specific evaluator and baseline settings without cross-profile fallback."""
    if profile not in VALID_PROFILES:
        raise ValueError(f"unsupported evaluation profile: {profile!r}")
    if profile == "feedback":
        source, overrides = settings, {}
    else:
        source = settings.get("final_profile")
        if not isinstance(source, dict):
            raise RuntimeError("final profile configuration is missing")
        overrides = source.get("evaluator_overrides", {})
        if not isinstance(overrides, dict):
            raise RuntimeError("final profile evaluator_overrides must be an object")
    base_eval = settings.get("evaluator")
    return {
        "evaluator": {**base_eval, **overrides, "profile": profile} if isinstance(base_eval, dict) else None,
        **{k: source.get(k) for k in ("baseline", "baseline_receipt", "baseline_receipt_sha256", "measurement_ready")},
    }


def physical_fingerprint(tests_dir: Path, settings: dict, profile: str = "feedback") -> str:
    """Bind the measured default to the exact physical oracle, profile, and public parameter domain."""
    active = resolve_profile_settings(settings, profile)
    paths = [tests_dir / "_handout/parameter_domain.json"]
    paths += [tests_dir / "pipeline" / name for name in (
        "domain.py", "eda_flow.py", "metrics.py", "runtime_identity.py",
    )]
    manifest_bytes = Path(active["evaluator"]["manifest"]).read_bytes()
    return _digest_document({
        "files": _digest_files(tests_dir, paths),
        "evaluator": active["evaluator"],
        "toolchain_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    })


def evaluation_fingerprint(tests_dir: Path, settings: dict, profile: str = "feedback") -> str:
    """Bind all score-affecting runtime code, inputs, dependencies and budget settings.

    Reference metadata is excluded to allow signing this fingerprint without a hash cycle.
    The toolchain manifest contains the installed tool and runtime dependency identities.
    """
    paths = list((tests_dir / "pipeline").glob("*.py"))
    paths += [tests_dir / relative for relative in (
        "_handout/interface.py", "verify.py", "loop_test_cli.py", "test.sh", "evaluation_config.json",
    )]
    return _digest_document({"physical": physical_fingerprint(tests_dir, settings, profile),
                             "files": _digest_files(tests_dir, paths),
                             "metadata_reader_sha256": hashlib.sha256(
                                 Path('/opt/task_infra/metadata.py').read_bytes()).hexdigest()})


def measured_baseline(tests_dir: Path, settings: dict, profile: str = "feedback") -> dict:
    active = resolve_profile_settings(settings, profile)
    baseline = active["baseline"]
    if not isinstance(baseline, dict):
        raise RuntimeError(f"measured default baseline is missing for profile {profile!r}")
    normalize_metrics(baseline, baseline)
    receipt_name = active["baseline_receipt"]
    if not isinstance(receipt_name, str) or not receipt_name:
        raise RuntimeError(f"measured default receipt path is missing for profile {profile!r}")
    receipt_bytes = (tests_dir / receipt_name).read_bytes()
    if hashlib.sha256(receipt_bytes).hexdigest() != active.get("baseline_receipt_sha256"):
        raise RuntimeError("measured default provenance receipt mismatch")
    receipt = json.loads(receipt_bytes)
    if (receipt.get("physical_evaluator_sha256") != physical_fingerprint(tests_dir, settings, profile)
            or receipt.get("metrics") != baseline):
        raise RuntimeError("measured default belongs to a different physical evaluator")
    if (receipt.get("kind") != "physical_default_measurement"
            or receipt.get("qualified") is not True):
        raise RuntimeError("normalization requires a qualified physical default measurement")
    runtime = receipt.get("runtime_identity", {})
    before = runtime.get("before") if isinstance(runtime, dict) else None
    manifest_sha256 = hashlib.sha256(Path(active["evaluator"]["manifest"]).read_bytes()).hexdigest()
    if (not isinstance(before, dict) or before.get("schema_version") != 1
            or before.get("status") != "verified" or runtime.get("after") != before
            or before.get("toolchain_manifest_sha256") != manifest_sha256):
        raise RuntimeError("measured default lacks stable verified physical runtime identities")
    domain = load_domain(tests_dir / "_handout/parameter_domain.json")
    default = canonicalize({}, domain)
    record = receipt.get("record", {})
    if (receipt.get("canonical_config") != default
            or record.get("config_hash") != configuration_key(default, domain)
            or record.get("status") != "ok" or record.get("fidelity") != "post_route"
            or record.get("metrics") != baseline):
        raise RuntimeError("normalization receipt does not describe the complete default flow")
    summarize_archive([record], baseline)
    return baseline


def summarize_search(run: dict, baseline: dict, wall_budget: float) -> dict[str, float]:
    """Convert the private broker ledger, never candidate output, into coarse feedback."""
    records = run["records"]
    counts = run["counts"]
    scores = empty_scores(float(run["wall_sec"]))
    scores.update({
        "grt_calls": counts["grt"],
        "post_route_calls": counts["post_route"],
        "failed_calls": sum(record.get("status") != "ok" for record in records),
        "timeout_calls": sum(record.get("status") == "timeout" for record in records),
        "cache_hits": counts.get("cache_hits", 0),
    })
    if not run["valid"]:
        return scores
    scores["valid"] = 1
    scores.update(summarize_archive(records, baseline))
    for fraction, key in ((0.25, "hv_at_25pct"), (0.5, "hv_at_50pct"), (0.75, "hv_at_75pct")):
        completed = [record for record in records if record["completed_wall_sec"] <= fraction * wall_budget]
        scores[key] = summarize_archive(completed, baseline)["hypervolume"]
    return scores


def score_submission(app_dir: Path, tests_dir: Path, *, profile: str = "feedback") -> dict:
    """Capture installed source/dependencies, perform one bounded search, and rescore its ledger.

    loop-test calls profile="feedback" (public 15 ns Ibex) and verify.py calls profile="final"
    (grader-only distinct Ibex timing profile normalized against its own default).
    Callers cannot supply a candidate-controlled evaluator, seed, time cap or baseline.
    """
    started = time.monotonic()
    config_bytes = (tests_dir / "evaluation_config.json").read_bytes()
    settings = json.loads(config_bytes)
    active = resolve_profile_settings(settings, profile)
    if settings.get("schema_version") != 1 or active["measurement_ready"] is not True:
        raise RuntimeError(f"physical evaluator calibration has not been completed for profile {profile!r}")
    baseline = measured_baseline(tests_dir, settings, profile)
    domain = load_domain(tests_dir / "_handout" / "parameter_domain.json")
    evaluator_config = config_from_mapping(active["evaluator"], domain=domain)
    limits = SearchLimits(**settings["limits"])
    runtime = {"before": verify_physical_runtime(evaluator_config, deadline=started + 30)}
    run = run_submission(app_dir, tests_dir, evaluator_config, domain=domain,
                         baseline=baseline, limits=limits)
    try:
        runtime["after"] = verify_physical_runtime(
            evaluator_config, deadline=min(time.monotonic() + 30, started + 7200),
        )
        if runtime["before"] != runtime["after"]:
            raise EvaluationFailure("evaluator_error", "physical runtime identity changed during search")
    except EvaluationFailure as exc:
        run["valid"] = False
        run["runtime_identity_error"] = str(exc)
        run["error"] = "; ".join(filter(None, (run.get("error"), "physical runtime verification failed")))
    scores = summarize_search(run, baseline, limits.wall_sec)
    scores["wall_sec"] = time.monotonic() - started
    if scores["wall_sec"] > 7200:
        scores = empty_scores(scores["wall_sec"])
        run["valid"] = False
        run["error"] = "end-to-end wall budget exceeded"
    return {
        "profile": profile,
        "scores": scores,
        "evaluation_sha256": evaluation_fingerprint(tests_dir, settings, profile),
        "baseline_receipt_sha256": active["baseline_receipt_sha256"],
        "runtime_identity": runtime,
        "search": run,
    }
