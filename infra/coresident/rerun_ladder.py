"""Signed baseline provenance and isolated live reference evaluations.

The fixed-baseline contract evaluates candidate/L1/L2/L3 concurrently and
reads its measured baseline from the release receipt. Historical contracts
retain their starter rerun. Each arm uses the ordinary candidate evaluator.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import stat
import tempfile
import time

try:
    from climb_bench.metadata import load_metadata, validate_metadata
except ModuleNotFoundError as exc:
    if exc.name != "climb_bench":
        raise
    from metadata import load_metadata, validate_metadata

RUNGS = ("L1", "L2", "L3")
REFERENCES = ("baseline", *RUNGS)
RECEIPT = "ladder/artifacts/release-rerun-v1.json"
FIXED_BASELINE_MODE = "fixed_signed_release"
FIXED_SCORE_AUTHORITY = "fixed_baseline_live_reference_reruns"
CORUN_EVALUATION_WALL_SEC = 5500.0


def fixed_baseline_mode(spec: dict) -> bool:
    mode = spec["rerun"].get("baseline_mode", "live_starter_rerun")
    if mode not in {"live_starter_rerun", FIXED_BASELINE_MODE}:
        raise ValueError("unknown baseline execution mode")
    return mode == FIXED_BASELINE_MODE


def reference_rungs(spec: dict) -> tuple[str, ...]:
    return RUNGS if fixed_baseline_mode(spec) else REFERENCES


def score_authority(spec: dict) -> str:
    return FIXED_SCORE_AUTHORITY if fixed_baseline_mode(spec) else "live_reference_reruns"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_input_binding(tests: Path) -> dict[str, str]:
    """Bind realized inputs that the immutable image creates during its build."""
    path = tests / "private" / "evaluation_instances.json"
    return {"private/evaluation_instances.json": sha256(path)} if path.is_file() else {}


def protocol_binding(tests: Path, spec: dict) -> dict:
    """Bind scientific/execution bytes independently of release metadata."""
    files = {}
    for path in sorted(tests.rglob("*.py")):
        relative = path.relative_to(tests)
        if (
            "_solution" in relative.parts
            or "__pycache__" in relative.parts
            or "ladder" in relative.parts
            or path.name.startswith("test_")
        ):
            continue
        files[relative.as_posix()] = sha256(path)
    # The runner restores these immutable inputs for candidate and references.
    # Configuration, schemas and dependency locks affect the execution contract
    # just as much as Python source does.
    for path in sorted((tests / "_handout").rglob("*")):
        if (
            path.is_file()
            and "__pycache__" not in path.parts
            and ".venv" not in path.parts
            and path.suffix not in {".pyc", ".md", ".txt"}
            and path.name != "Dockerfile"
        ):
            files[path.relative_to(tests).as_posix()] = sha256(path)
    if (tests / "test.sh").is_file():
        files["test.sh"] = sha256(tests / "test.sh")
    for name in ("calibration/reference_bounds.json",):
        path = tests / name
        if path.is_file():
            files[name] = sha256(path)
    bundle_loader = tests / "_solution" / "reference_bundle.py"
    if bundle_loader.is_file():
        files["_solution/reference_bundle.py"] = sha256(bundle_loader)
    for path in sorted((tests / "private").glob("release_panel*.json")):
        files[path.relative_to(tests).as_posix()] = sha256(path)
    for path in sorted((tests / "private").glob("reference*.json")):
        files[path.relative_to(tests).as_posix()] = sha256(path)
    infra = Path(os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"))
    for name in ("candidate_exec.py", "rerun_ladder.py", "snapshot_restore.py"):
        files[f"infra/{name}"] = sha256(infra / name)
    files["infra/metadata.py"] = sha256(Path(load_metadata.__code__.co_filename))
    keys = (
        "metric",
        "direction",
        "held_out",
        "tie_tolerance",
        "horizon",
        "time_limit_sec",
        "time_limit_sec_per_instance",
        "instance_wall_sec_by_dimension",
        "evaluations_per_dimension",
        "max_query_budget",
        "target_log10_exponents",
        "target_hit_credit",
        "instance_distribution",
        "scientific_scope",
        "scientific_level",
        "error_contract",
        "frontierstats_problem",
        "aggregation",
        "ladder_mode",
        "rerun",
    )
    contract = {key: spec[key] for key in keys if key in spec}
    contract["rerun"] = {
        key: value
        for key, value in contract["rerun"].items()
        if key not in {"signature_sha256", "signature_file"}
    }
    payload = {"files": files, "contract": contract}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {"sha256": hashlib.sha256(encoded).hexdigest(), **payload}


def _release_protocol_sha256(tests: Path, spec: dict) -> str:
    """Verify an explicit installed-source derivation before using old evidence."""
    current = protocol_binding(tests, spec)
    declaration = spec.get("historical_installation_binding")
    if declaration is None:
        return current["sha256"]
    if (not isinstance(declaration, dict)
            or declaration.get("file") != "ladder/current_installation_binding.json"):
        raise ValueError("unsupported historical installation binding")
    path = tests / declaration["file"]
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
        raise ValueError("installation binding must be a bounded regular file")
    if sha256(path) != declaration.get("sha256"):
        raise ValueError("installation binding digest mismatch")
    binding = json.loads(path.read_text())
    if (not isinstance(binding, dict) or binding.get("schema_version") != 1
            or binding.get("current_protocol")
            != {key: value for key, value in current.items() if key != "sha256"}):
        raise ValueError("current implementation differs from its installation binding")
    if binding.get("current_spec") != {
        key: value for key, value in spec.items() if key != "historical_installation_binding"
    }:
        raise ValueError("current ladder contract differs from its installation binding")
    historical = binding.get("historical_protocol")
    if (not isinstance(historical, dict) or set(historical) != {"files", "contract"}
            or not isinstance(historical["files"], dict)):
        raise ValueError("invalid historical protocol binding")
    # Gamma changes interpolation after scoring. Reuse measurements only for
    # an explicit transition to linear interpolation, with all other fields equal.
    expected = current["contract"]
    if "reward_gamma_change" in binding:
        change = binding["reward_gamma_change"]
        horizon = expected.get("horizon", {})
        if (change != {"measured": 1.5, "installed": 1.0}
                or horizon.get("gamma") != change["installed"]
                or isinstance(horizon["gamma"], bool)):
            raise ValueError("invalid reward gamma change")
        expected = {**expected, "horizon": {**horizon, "gamma": change["measured"]}}
    if historical["contract"] != expected:
        raise ValueError("historical scientific contract differs")
    encoded = json.dumps(historical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _evidence_file(tests: Path, relative: str) -> Path:
    path = Path(relative)
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.parts[:2] != ("ladder", "artifacts")
    ):
        raise ValueError("invalid ladder evidence path")
    result = tests / path
    if result.is_symlink() or not result.is_file() or result.stat().st_size > 8_000_000:
        raise ValueError("ladder evidence must be one bounded regular file")
    if not result.resolve().is_relative_to(tests.resolve()):
        raise ValueError("ladder evidence escaped the grader")
    return result


def release_receipt_path(spec: dict) -> str:
    """Select one versioned receipt without replacing historical signatures."""
    relative = spec.get("rerun", {}).get("signature_file")
    if not isinstance(relative, str) or re.fullmatch(
        r"ladder/artifacts/[a-z0-9][a-z0-9_.-]{0,127}\.json", relative
    ) is None:
        raise ValueError("rerun release receipt is not configured")
    return relative


def baseline_binding(report: dict, measurement_sha256: str) -> dict:
    """Describe the single baseline measurement without inventing a score."""
    summary = report["candidate_summary"]
    return {
        "value": summary["metric"],
        "source_sha256": report["candidate_sha256"],
        "measurement_sha256": measurement_sha256,
        "calibration_image": report["image_digest"],
        "protocol_sha256": report["protocol"]["sha256"],
        "runtime_inputs": report["runtime_inputs"],
        "evaluation": summary,
        "evaluation_budget": report["evaluation_budget"],
        "requested_resources": report["requested_resources"],
    }


def load_release(tests: Path, spec: dict, sources: dict[str, str]) -> dict:
    if spec.get("ladder_mode") != "rerun" or spec.get("release_blocked", True):
        raise ValueError("the live ladder has not been formally signed")
    config = spec["rerun"]
    receipt_file = release_receipt_path(spec)
    path = _evidence_file(tests, receipt_file)
    digest = sha256(path)
    if digest != config.get("signature_sha256"):
        raise ValueError("rerun release receipt signature mismatch")
    receipt = json.loads(path.read_text())
    fixed = fixed_baseline_mode(spec)
    if (
        receipt.get("schema_version") != (4 if fixed else 3)
        or receipt.get("ladder_mode") != "rerun"
        or receipt.get("score_authority") != score_authority(spec)
        or (fixed and config.get("score_authority") != FIXED_SCORE_AUTHORITY)
        or receipt.get("metric") != spec["metric"]
        or receipt.get("sources") != sources
        or receipt.get("protocol_sha256") != _release_protocol_sha256(tests, spec)
        or receipt.get("runtime_inputs") != runtime_input_binding(tests)
        or not re.fullmatch(
            r"ghcr\.io/[^@]+@sha256:[0-9a-f]{64}",
            str(receipt.get("calibration_image", "")),
        )
    ):
        raise ValueError("rerun receipt source/protocol binding mismatch")
    evidence = receipt.get("evidence")
    if not isinstance(evidence, dict) or "formal" not in evidence:
        raise ValueError("formal calibration evidence is missing")
    for item in evidence.values():
        if sha256(_evidence_file(tests, item["file"])) != item["sha256"]:
            raise ValueError("formal calibration evidence signature mismatch")
    scores = receipt["audit_scores"]
    if set(scores) != {"baseline", *RUNGS} or not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in scores.values()
    ):
        raise ValueError("invalid audit scores")
    if fixed:
        baseline_evidence = evidence.get("baseline")
        if not isinstance(baseline_evidence, dict):
            raise ValueError("measured baseline evidence is missing")
        baseline_report = json.loads(
            _evidence_file(tests, baseline_evidence["file"]).read_text()
        )
        baseline = baseline_binding(baseline_report, baseline_evidence["sha256"])
        if (
            receipt.get("fixed_baseline") != baseline
            or baseline["value"] != scores["baseline"]
            or baseline["source_sha256"] != sources["baseline"]
            or baseline["calibration_image"] != receipt["calibration_image"]
            or baseline["protocol_sha256"] != receipt["protocol_sha256"]
            or baseline["runtime_inputs"] != receipt["runtime_inputs"]
            or spec.get("baseline") != {
                "value": baseline["value"], "source": "release_calibration",
                "authority": "signed_release",
                "source_sha256": baseline["source_sha256"],
                "measurement_sha256": baseline["measurement_sha256"],
                "signature_file": receipt_file, "signature_sha256": digest,
            }
        ):
            raise ValueError("fixed baseline source/measurement binding mismatch")
    for rung in RUNGS:
        meta = load_metadata(tests / "ladder" / rung.lower() / "meta.yaml")
        validate_metadata(meta, rung=rung, mode="rerun")
        score = meta["score"]
        attributes = meta["attributes"]
        if (
            not score["eligible"]
            or attributes.get("signature_file") != receipt_file
            or score.get("signature_sha256") != digest
            or score.get("source_sha256") != sources[rung]
            or attributes.get("authority") != "audit_only"
            or score.get("value") != scores[rung]
        ):
            raise ValueError(f"{rung} signed metadata mismatch")
    return receipt


def check_inputs(candidate: dict, live: dict) -> None:
    """A healthy submission and every rung must have seen the same full inputs."""
    if not candidate["complete"]:
        return
    for rung, reference in live["references"].items():
        if rung == "baseline" and not reference["complete"]:
            continue
        for key in (
            "cases",
            "public_cases",
            "input_fingerprint_sha256",
            "public_input_fingerprint_sha256",
        ):
            if candidate.get(key) != reference.get(key):
                raise ValueError(f"{rung} reference and candidate differ in {key}")


def _check_reference_result(rung: str, result: dict) -> None:
    """A reference must finish normally before it can define a live rung."""
    starter_rejected = (
        rung == "baseline"
        and result.get("failure_mode") == "F3_degenerate"
        and result.get("execution_ok")
        and result["metric"] == 0.0
    )
    if (
        (not result["complete"] and not starter_rejected)
        or result["validity"] != 1.0
        or not math.isfinite(result["metric"])
        or result.get("failed_cases", 0) != 0
    ):
        raise RuntimeError(
            f"{rung} reference did not pass its complete evaluation: {result}"
        )


def select_resources(spec: dict, ordinal: int, *, parallel: bool = True) -> dict:
    """Give each simultaneous CPU arm a disjoint CPU set."""
    config = spec["rerun"]
    count = int(config["cpus_per_arm"])
    available = sorted(os.sched_getaffinity(0))
    # A reference process inherits its parent's original mask at fork. The
    # candidate is pinned only after every reference has been started.
    arms = len(reference_rungs(spec)) + 1 if parallel else 1
    if count <= 0 or not 0 <= ordinal < arms:
        raise ValueError("invalid CPU arm allocation")
    required = arms * count
    if len(available) < required:
        raise RuntimeError(f"evaluation requires at least {required} visible CPUs")
    selected = available[ordinal * count : (ordinal + 1) * count]
    os.sched_setaffinity(0, selected)
    os.environ["TASK_CPU_AFFINITY_LOCK"] = "1"
    result = {"cpu_affinity": selected, "cpus_per_arm": count,
              "affinity_enforcement": "seccomp_deny_sched_setaffinity"}
    return result


def resource_usage() -> dict:
    """Report Linux process observations; affinity does not reserve CPUs."""
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "process_threads": len(list(Path("/proc/self/task").iterdir())),
        "process_peak_rss_kib": own.ru_maxrss,
        "largest_reaped_child_peak_rss_kib": children.ru_maxrss,
        "process_cpu_sec": own.ru_utime + own.ru_stime,
        "reaped_children_cpu_sec": children.ru_utime + children.ru_stime,
        "numeric_thread_environment": {
            key: os.environ.get(key) for key in (
                "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "exclusive_physical_cpus": False,
    }


def _reference_worker(
    tests, spec, rung, evaluate, summarize, install, connection, audit
):
    os.setsid()
    try:
        resources = select_resources(spec, reference_rungs(spec).index(rung) + 1)
        python = spec["rerun"]["reference_python"]
        with tempfile.TemporaryDirectory(prefix=f"task_reference_{rung}_") as temporary:
            app = Path(temporary)
            app.chmod(0o755)
            for source in (tests / "_handout").iterdir():
                if source.is_file():
                    shutil.copy2(source, app / source.name)
            if rung != "baseline":
                install(rung, app)
            result = evaluate(
                app_dir=str(app),
                python_executable=python,
                audit_path=audit,
                resources_prepared=True,
            )
            resources["observed_usage"] = resource_usage()
            summary = {**summarize(result), "resources": resources}
            connection.send({"rung": rung, "result": summary})
    except BaseException as exc:
        connection.send({"rung": rung, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        connection.close()


@contextmanager
def live_references(tests, spec, evaluate, summarize, install):
    """Run exactly the contract's live rungs alongside the candidate arm."""
    tests = Path(tests)
    context = multiprocessing.get_context("fork")
    processes = []
    connections = []
    affinity = os.sched_getaffinity(0)
    previous_lock = os.environ.get("TASK_CPU_AFFINITY_LOCK")
    started = time.monotonic()
    base_limit = float(spec["time_limit_sec"])
    corun_limit = CORUN_EVALUATION_WALL_SEC if base_limit == 5100.0 else base_limit
    deadline = started + corun_limit + 120.0
    private = tests / "private" / "live_ladder"
    private.mkdir(mode=0o700, exist_ok=True)
    rungs = reference_rungs(spec)
    try:
        for rung in rungs:
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(
                target=_reference_worker,
                args=(
                    tests,
                    spec,
                    rung,
                    evaluate,
                    summarize,
                    install,
                    sender,
                    str(private / f"{rung}-evaluation.json"),
                ),
            )
            process.start()
            sender.close()
            processes.append(process)
            connections.append(receiver)
        candidate_resources = select_resources(spec, 0)

        def collect():
            # Capture the candidate before joining reference children, so its
            # reaped-child usage does not include the reference workers.
            candidate_resources["observed_usage"] = resource_usage()
            summaries = {}
            for rung, process, connection in zip(
                rungs, processes, connections, strict=True
            ):
                if not connection.poll(max(0.0, deadline - time.monotonic())):
                    raise TimeoutError(
                        f"{rung} reference exceeded the final verifier budget"
                    )
                message = connection.recv()
                process.join(timeout=10)
                if message.get("rung") != rung or "error" in message:
                    raise RuntimeError(
                        f"{rung} reference failed: {message.get('error')}"
                    )
                if process.exitcode != 0:
                    raise RuntimeError(f"{rung} reference process did not complete")
                result = message["result"]
                _check_reference_result(rung, result)
                summaries[rung] = result
            return {
                "references": summaries,
                "candidate_resources": candidate_resources,
                "total_wall_sec": time.monotonic() - started,
                "score_authority": score_authority(spec),
            }

        yield collect
    finally:
        for process in processes:
            if process.is_alive():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.join(timeout=10)
        for connection in connections:
            connection.close()
        os.sched_setaffinity(0, affinity)
        if previous_lock is None:
            os.environ.pop("TASK_CPU_AFFINITY_LOCK", None)
        else:
            os.environ["TASK_CPU_AFFINITY_LOCK"] = previous_lock
