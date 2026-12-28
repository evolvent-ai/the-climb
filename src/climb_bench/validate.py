"""Validate a task directory against The Climb v3.1/v3.2 task spec.

Static, Docker-free check: the co-resident layout, config well-formedness,
and the cross-file invariants (ladder spec sanity,
per-rung meta.yaml provenance). It does NOT run the verifier or
the reference-ordering release gate — that needs Harbor + Docker and is run
separately.

The older v2 contract (datagen.py mirror, tests/evaluate.py,
tests/ladder.json, tests/_baseline, tests/_ladder/L*) is SUPERSEDED and no
longer checked here.
"""
from __future__ import annotations

import configparser
import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .image_identity import baseline_binding_identity, baseline_runtime_identity
from .metadata import load_metadata, validate_metadata
from .reference_evidence import MANIFEST, EvidenceManifest, read_reference_evidence_manifest
from .source_materialization import has_locked_materialization

# A task's [metadata].primary_subset must be one of these.
KNOWN_SUBSETS = {
    # AI
    "kernel_cuda",
    "large_language_models",
    "multimodal_ai",
    "ai4sci",
    "brave_ai",
    # General
    "natural_science",
    "ee",
    "computer_science",
    "simulation",
    "statistics_optimization",
}

# v3.1 required files, relative to the task dir. The co-resident grader lives
# under tests/; the agent-facing sandbox under environment/. Harbor builds
# exactly ONE image per task from environment/Dockerfile (build context =
# environment/); the verifier runs in that image (shared: the agent container;
# separate: a fresh container) or a prebuilt docker_image — it never builds a
# tests/Dockerfile, so that is NOT a required file. Reference rungs live in
# tests/ladder/l{1..4}/meta.yaml (precomputed) — solution/ may sit at the task
# root or under tests/_solution/, so it is NOT a required
# top-level path here.
_REQUIRED_FILES = [
    "instruction.md",
    "task.toml",
    "environment/Dockerfile",
    "tests/test.sh",
    "tests/verify.py",
    "tests/loop_test_cli.py",
    "tests/pipeline/__init__.py",
    "tests/pipeline/step_1_submission.py",
    "tests/pipeline/step_2_runner.py",
    "tests/pipeline/step_3_scorer.py",
    "tests/ladder/spec.json",
    "tests/ladder/l1/meta.yaml",
    "tests/ladder/l2/meta.yaml",
    "tests/ladder/l3/meta.yaml",
    "tests/ladder/l4/meta.yaml",
]
_REQUIRED_DIRS = [
    "environment",
    "tests",
    "tests/pipeline",
    "tests/ladder",
]

# Honest L4 horizons use an explicit `type`, or a `gamma`-bearing bound.
_HORIZON_TYPES = {"theoretical_bound", "oracle", "roofline", "proxy"}

# The reward-bearing rungs (l4 is the horizon, not a reward rung).
_REWARD_RUNGS = ("l1", "l2", "l3")
_ALL_RUNGS = ("l1", "l2", "l3", "l4")

CURRENT_SCHEMA_VERSION = "3.2"
LEGACY_SCHEMA_VERSION = "3.1"

_ALLOWED_EVALUATION_CONTRACTS = {
    ("eval_only", "source_rerun"),
    ("eval_only", "artifact_eval"),
    ("train_eval", "train_reproduce"),
}
_LEGACY_PROTOCOL_BY_KIND = {
    "eval_only": "source_rerun",
    "train_eval": "train_reproduce",
}


@dataclass
class Report:
    task: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def __str__(self) -> str:
        head = f"{'PASS' if self.ok else 'FAIL'}  {self.task}"
        lines = [head]
        lines += [f"  error:   {e}" for e in self.errors]
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)


@dataclass(frozen=True)
class EvaluationContract:
    """A validated evaluation contract resolved from task.toml."""

    schema_version: str
    kind: str
    protocol: str
    legacy: bool


def resolve_evaluation_contract(
    cfg: dict, r: Report
) -> EvaluationContract | None:
    """Resolve and validate the versioned evaluation contract in ``cfg``.

    Schema 3.1 remains readable for existing tasks: ``[task].kind`` implies
    ``source_rerun`` or ``train_reproduce``.  Schema 3.2 moves both fields to
    ``[metadata.evaluation]`` so Harbor preserves them. Mixing the two
    authorities is rejected rather than guessed.
    """

    schema_version = cfg.get("schema_version")
    if schema_version is None:
        r.errors.append(
            "task.toml: schema_version is missing; supported versions are "
            f'{LEGACY_SCHEMA_VERSION!r} and {CURRENT_SCHEMA_VERSION!r}'
        )
        return None
    if (
        not isinstance(schema_version, str)
        or schema_version not in {LEGACY_SCHEMA_VERSION, CURRENT_SCHEMA_VERSION}
    ):
        r.errors.append(
            f"task.toml: unsupported schema_version={schema_version!r}; supported "
            f"versions are {LEGACY_SCHEMA_VERSION!r} and {CURRENT_SCHEMA_VERSION!r}"
        )
        return None

    task = cfg.get("task")
    if not isinstance(task, dict):
        r.errors.append("task.toml: [task] must be a table")
        return None

    metadata = cfg.get("metadata")
    metadata_evaluation = (
        metadata.get("evaluation") if isinstance(metadata, dict) else None
    )
    start_errors = len(r.errors)

    if schema_version == LEGACY_SCHEMA_VERSION:
        if "evaluation_protocol" in task:
            r.errors.append(
                "task.toml: schema 3.1 does not support "
                "[task].evaluation_protocol; migrate to schema 3.2 and declare "
                "[metadata.evaluation].kind plus [metadata.evaluation].protocol"
            )
        if isinstance(metadata, dict) and "evaluation" in metadata:
            r.errors.append(
                "task.toml: [metadata.evaluation] requires schema 3.2; either "
                "remove it and use the schema 3.1 [task].kind contract, or bump "
                "schema_version to \"3.2\""
            )

        kind = task.get("kind")
        if not isinstance(kind, str) or kind not in _LEGACY_PROTOCOL_BY_KIND:
            r.errors.append(
                "task.toml: schema 3.1 [task].kind must be 'eval_only' or "
                f"'train_eval', got {kind!r}"
            )
            return None
        if len(r.errors) != start_errors:
            return None
        return EvaluationContract(
            schema_version=LEGACY_SCHEMA_VERSION,
            kind=kind,
            protocol=_LEGACY_PROTOCOL_BY_KIND[kind],
            legacy=True,
        )

    # Schema 3.2 has one canonical authority under Harbor-preserved metadata.
    for field in ("kind", "evaluation_protocol"):
        if field in task:
            r.errors.append(
                f"task.toml: schema 3.2 forbids legacy [task].{field}; declare "
                "kind and protocol only under [metadata.evaluation]"
            )

    if not isinstance(metadata_evaluation, dict):
        r.errors.append(
            "task.toml: schema 3.2 requires a [metadata.evaluation] table with "
            "explicit kind and protocol"
        )
        return None

    expected_evaluation_keys = {"kind", "protocol"}
    actual_evaluation_keys = set(metadata_evaluation)
    if actual_evaluation_keys != expected_evaluation_keys:
        missing = sorted(expected_evaluation_keys - actual_evaluation_keys)
        extra = sorted(actual_evaluation_keys - expected_evaluation_keys)
        r.errors.append(
            "task.toml: [metadata.evaluation] must contain exactly 'kind' and "
            f"'protocol'; missing={missing}, extra={extra}"
        )

    kind = metadata_evaluation.get("kind")
    protocol = metadata_evaluation.get("protocol")
    known_kinds = {candidate[0] for candidate in _ALLOWED_EVALUATION_CONTRACTS}
    known_protocols = {candidate[1] for candidate in _ALLOWED_EVALUATION_CONTRACTS}

    kind_valid = isinstance(kind, str) and kind in known_kinds
    protocol_valid = isinstance(protocol, str) and protocol in known_protocols
    if not kind_valid:
        r.errors.append(
            "task.toml: [metadata.evaluation].kind must be 'eval_only' or "
            f"'train_eval', got {kind!r}"
        )
    if not protocol_valid:
        r.errors.append(
            "task.toml: [metadata.evaluation].protocol must be 'source_rerun', "
            f"'artifact_eval', or 'train_reproduce', got {protocol!r}"
        )
    if kind_valid and protocol_valid and (kind, protocol) not in _ALLOWED_EVALUATION_CONTRACTS:
        r.errors.append(
            "task.toml: illegal evaluation contract "
            f"kind={kind!r}, protocol={protocol!r}; allowed pairs are "
            "eval_only+source_rerun, eval_only+artifact_eval, and "
            "train_eval+train_reproduce"
        )

    if len(r.errors) != start_errors:
        return None
    return EvaluationContract(
        schema_version=CURRENT_SCHEMA_VERSION,
        kind=kind,
        protocol=protocol,
        legacy=False,
    )


def _check_public_network_contract(cfg: dict, r: Report) -> None:
    """Enforce the uniform shared + public network contract for every task."""

    for table_name in ("agent", "verifier", "environment"):
        table = cfg.get(table_name)
        value = table.get("network_mode") if isinstance(table, dict) else None
        if value != "public":
            r.errors.append(
                f"task.toml: [{table_name}].network_mode must be 'public', "
                f"got {value!r}"
            )
        if isinstance(table, dict) and "allowed_hosts" in table:
            r.errors.append(
                f"task.toml: [{table_name}].allowed_hosts must be absent when "
                f"network_mode='public', got {table.get('allowed_hosts')!r}"
            )

    verifier = cfg.get("verifier")
    environment_mode = (
        verifier.get("environment_mode") if isinstance(verifier, dict) else None
    )
    if environment_mode != "shared":
        r.errors.append(
            "task.toml: [verifier].environment_mode must be 'shared', "
            f"got {environment_mode!r}"
        )
    if isinstance(verifier, dict) and "environment" in verifier:
        r.errors.append(
            "task.toml: [verifier].environment is forbidden when "
            "environment_mode='shared'; the verifier runs in the agent container"
        )

    # [internet] is retired (2026-07-30): all sandboxes are networked by
    # default, so the three network_mode='public' keys are the single network
    # declaration. Scored-worker offline-ness is a mechanism property of
    # infra/coresident/candidate_exec.py, not a per-task claim. Reject any
    # leftover or reintroduced table instead of silently ignoring it.
    if "internet" in cfg:
        r.errors.append(
            "task.toml: [internet] is retired — remove the table; the three "
            "network_mode='public' keys are the only network declaration, and "
            "scored-worker offline-ness is enforced by "
            "infra/coresident/candidate_exec.py"
        )


# --- checks -----------------------------------------------------------------


def _check_layout(task_dir: Path, r: Report) -> None:
    for rel in _REQUIRED_FILES:
        if not (task_dir / rel).is_file():
            r.errors.append(f"missing required file: {rel}")
    for rel in _REQUIRED_DIRS:
        if not (task_dir / rel).is_dir():
            r.errors.append(f"missing required directory: {rel}")
    _check_no_task_compose(task_dir, r)


# Harbor 0.25.0 recognizes only docker-compose.yaml; on Modal it selects DinD,
# which drops GPU passthrough and network isolation. Other common names are rejected
# as misleading task-level config. Local jailing uses the repo overlay explicitly.
def _check_no_task_compose(task_dir: Path, r: Report) -> None:
    environment = task_dir / "environment"
    for name in ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml"):
        if not (environment / name).exists():
            continue
        reason = ("selects Modal DinD and loses GPU passthrough"
                  if name == "docker-compose.yaml"
                  else "is not recognized by Harbor 0.25.0")
        r.errors.append(
            f"environment/{name} is not allowed: {reason}; canonical The Climb "
            "tasks are single-container. Remove it; jailed local runs explicitly pass "
            "--extra-docker-compose infra/docker-compose.local.yaml")


def empty_submodules(task_dir: Path) -> list[Path]:
    """Paths of this task's git submodules that are missing or empty.

    A clone without --recursive leaves submodule directories empty; a docker
    build then fails deep inside uv/pip with a confusing error. Detect it
    here and say the fix instead. Also used by `build-image` (cli.py).
    """
    task_dir = task_dir.resolve()
    root = task_dir
    while not (root / ".gitmodules").is_file():
        if root.parent == root:
            return []  # no .gitmodules anywhere up the tree: nothing to check
        root = root.parent
    modules = configparser.ConfigParser(interpolation=None)
    modules.read(root / ".gitmodules", encoding="utf-8")
    empty: list[Path] = []
    for section in modules.values():
        if "path" not in section:
            continue
        sub = (root / section["path"]).resolve()
        if not sub.is_relative_to(task_dir):
            continue
        if not sub.is_dir() or not any(sub.iterdir()):
            lock = section.get("task-materialization")
            if lock and has_locked_materialization(task_dir, sub, section.get("url", ""), lock):
                continue
            empty.append(sub)
    return empty


def _check_submodules(task_dir: Path, r: Report) -> None:
    for sub in empty_submodules(task_dir):
        r.errors.append(
            f"{sub.relative_to(task_dir.resolve())} is an empty git submodule "
            f"— run: git submodule update --init --recursive")


def _check_reference_evidence(task_dir: Path, r: Report) -> EvidenceManifest | None:
    manifest = task_dir / MANIFEST
    if not manifest.exists() and not manifest.is_symlink():
        return
    root = next(
        (parent for parent in task_dir.resolve().parents if (parent / "infra/coresident").is_dir()),
        None,
    )
    if root is None:
        r.errors.append("reference evidence requires its archive and shared build context")
        return
    try:
        return read_reference_evidence_manifest(task_dir, root, task_dir / "tests")
    except (ValueError, OSError) as exc:
        r.errors.append(f"reference evidence manifest: {exc}")


def _check_task_toml(task_dir: Path, r: Report) -> None:
    p = task_dir / "task.toml"
    if not p.is_file():
        return
    try:
        cfg = tomllib.loads(p.read_text())
    except (tomllib.TOMLDecodeError, OSError) as e:
        r.errors.append(f"task.toml does not parse: {e}")
        return

    resolve_evaluation_contract(cfg, r)
    _check_public_network_contract(cfg, r)

    metadata = cfg.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    subset = metadata.get("primary_subset")
    if subset is None:
        r.errors.append("task.toml: [metadata].primary_subset is missing — "
                        f"must be one of {sorted(KNOWN_SUBSETS)}")
    elif subset not in KNOWN_SUBSETS:
        r.errors.append(f"task.toml: [metadata].primary_subset='{subset}' is not "
                        f"a known subset; must be one of {sorted(KNOWN_SUBSETS)}")

    # [agent] carries no jail field: jailing is the runner's --agent-import-path
    # choice, not a task.toml declaration.
    # timeout_sec is strongly recommended (Harbor default is NO agent timeout) but
    # only warned, not required.
    agent = cfg.get("agent")
    if not isinstance(agent, dict):
        agent = {}
    if "timeout_sec" not in agent:
        r.warnings.append("task.toml: [agent].timeout_sec is unset "
                          "(Harbor default is NO timeout — recommend setting it)")
    verifier = cfg.get("verifier")
    if not isinstance(verifier, dict):
        verifier = {}
    if "timeout_sec" not in verifier:
        r.warnings.append("task.toml: [verifier].timeout_sec is unset (defaults to 600s)")

    # Budgets: types only. The current layout has no environment/main.py self-eval block, so
    # there is nothing to cross-check; dev_runs is not expected.
    budgets = cfg.get("budgets")
    if not isinstance(budgets, dict):
        budgets = {}
    for key in ("max_tests", "infer_wall_sec", "merge_wall_sec", "dev_runs"):
        if key in budgets and not isinstance(budgets[key], int):
            r.errors.append(f"task.toml: [budgets].{key} must be an int, "
                            f"got {budgets[key]!r}")


def _check_ladder_spec(task_dir: Path, r: Report) -> None:
    """tests/ladder/spec.json: metric, direction, and an honest L4 horizon.

    Two accepted horizon shapes:
      - typed form: horizon.type in _HORIZON_TYPES (value may be null while the
        anchor is pending).
      - untyped form: no `type`, but a `gamma`-bearing combinatorial bound
        (value may be null).
    """
    import json
    p = task_dir / "tests" / "ladder" / "spec.json"
    if not p.is_file():
        return  # missing-file error already reported by _check_layout
    try:
        spec = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError) as e:
        r.errors.append(f"tests/ladder/spec.json does not parse: {e}")
        return

    if "metric" not in spec:
        r.errors.append("ladder/spec.json: no 'metric'")
    if spec.get("direction") not in ("lower", "higher"):
        r.errors.append("ladder/spec.json: 'direction' must be 'lower' or 'higher'")

    mode = spec.get("ladder_mode")
    if mode is not None and mode not in ("precomputed", "rerun"):
        r.errors.append(f"ladder/spec.json: ladder_mode={mode!r} must be "
                        "'precomputed' or 'rerun'")

    horizon = spec.get("horizon")
    if not isinstance(horizon, dict):
        r.errors.append("ladder/spec.json: 'horizon' block is missing or not a table")
        return
    htype = horizon.get("type")
    has_gamma = horizon.get("gamma") is not None
    if htype is not None:
        if htype not in _HORIZON_TYPES:
            r.errors.append(
                f"ladder/spec.json: horizon.type={htype!r} must be one of "
                f"{sorted(_HORIZON_TYPES)}")
    elif not has_gamma:
        r.errors.append(
            "ladder/spec.json: horizon must declare an honest L4 bound — either "
            f"a 'type' in {sorted(_HORIZON_TYPES)} or a 'gamma'-bearing bound")
    # value may be null (anchor pending → release-blocked); that is allowed.


def _live_calibration(task_dir: Path, spec: dict, evidence: EvidenceManifest | None) -> str | None:
    """Match an accepted rerun receipt to the archived file the grader installs."""
    if (spec.get("ladder_mode") != "rerun" or spec.get("release_ready") is not True
            or spec.get("release_blocked") is not False or spec.get("mode_decision_pending") is not False
            or evidence is None):
        return None
    receipt = spec.get("calibration")
    if not isinstance(receipt, dict) or not isinstance(receipt.get("file"), str):
        return None
    for entry in evidence.files:
        if (entry.destination.relative_to(task_dir / "tests").as_posix() == "ladder/" + receipt["file"]
                and entry.sha256 == receipt.get("sha256")):
            return entry.sha256
    return None


def _check_rung_meta(task_dir: Path, r: Report, evidence: EvidenceManifest | None = None) -> None:
    """Validate one shared current schema without promoting audit observations."""
    try:
        spec = json.loads((task_dir / "tests/ladder/spec.json").read_text())
    except (OSError, json.JSONDecodeError):
        spec = {}
    if not isinstance(spec, dict):
        spec = {}
    live = spec.get("ladder_mode") == "rerun"
    signature = _live_calibration(task_dir, spec, evidence)
    rerun_rungs = spec.get("rerun_rungs")
    for rung in _ALL_RUNGS:
        p = task_dir / "tests" / "ladder" / rung / "meta.yaml"
        if not p.is_file():
            continue  # missing-file error already reported by _check_layout
        try:
            meta = load_metadata(p)
            validate_metadata(meta, rung=rung, mode=spec.get("ladder_mode"))
            for key in ("metric", "direction"):
                field = "name" if key == "metric" else key
                if key in spec and meta["metric"][field] != spec[key]:
                    raise ValueError(f"metadata metric.{field} differs from ladder/spec.json")
        except (ValueError, OSError) as exc:
            r.errors.append(f"{p.relative_to(task_dir)}: {exc}")
            continue
        if rung not in _REWARD_RUNGS:
            continue
        score = meta["score"]
        # A signed live rung has no fixed value. The grader checks the actual
        # receipt bytes and the order of the measurements on each evaluation.
        signed_live = (
            signature is not None and score["signature_sha256"] == signature
            and isinstance(rerun_rungs, list) and rung.upper() in rerun_rungs
        )
        if not score["eligible"] or (score["value"] is None and not signed_live):
            meaning = (
                "rerun: scores measured live; runtime release and ordering checks required"
                if live else "release-blocked: rung scores unsigned, reward degrades to 0"
            )
            r.warnings.append(
                f"{p.relative_to(task_dir)}: score is not eligible ({meaning})")


def _check_flow_runtime_identity(task_dir: Path, r: Report) -> None:
    """Check source bindings offline; installed gates verify the actual archive bytes."""
    if task_dir.name != "chip_design_flow_optimization":
        return
    try:
        configuration = (task_dir / "tests/evaluation_config.json").read_bytes()
        receipt_name = Path(json.loads(configuration)["baseline_receipt"])
        if receipt_name.name != str(receipt_name):
            raise ValueError("Flow baseline_receipt must name a file under tests/")
        binding = (task_dir / "tests" / receipt_name).read_bytes()
        if receipt_name != Path("default_measurement.json"):
            original_path = json.loads(binding)["identity_rebinding"]["original_path"]
            if original_path != f"tasks/ee/{task_dir.name}/tests/default_measurement.json":
                raise ValueError("Flow binding must identify its original default_measurement.json")
        original_file = task_dir / "tests/default_measurement.json"
        repository = task_dir.resolve().parents[2]
        if original_file.is_file():
            original = original_file.read_bytes()
            baseline_runtime_identity(configuration, binding, original)
        else:
            manifest = read_reference_evidence_manifest(task_dir, repository, task_dir / "tests")
            selected = [
                entry for entry in manifest.files if entry.destination == original_file
            ] if manifest else []
            if len(selected) != 1:
                raise ValueError("Flow original receipt must be selected by its evidence manifest")
            baseline_binding_identity(
                configuration, binding, original_receipt_sha256=selected[0].sha256,
            )
            r.warnings.append(
                "Flow source bindings verified; original receipt bytes and installed runtime "
                "require the managed-image identity gate")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        r.errors.append(f"Flow runtime identity: {exc}")


def validate_task(task_dir: str | Path) -> Report:
    """Run every static v3.1/v3.2 check against one task directory."""
    task_dir = Path(task_dir)
    r = Report(task=task_dir.name)
    if not task_dir.is_dir():
        r.errors.append(f"not a directory: {task_dir}")
        return r
    _check_layout(task_dir, r)
    _check_submodules(task_dir, r)
    evidence = _check_reference_evidence(task_dir, r)
    _check_task_toml(task_dir, r)
    _check_ladder_spec(task_dir, r)
    _check_rung_meta(task_dir, r, evidence)
    _check_flow_runtime_identity(task_dir, r)
    return r
