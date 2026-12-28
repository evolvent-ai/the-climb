"""Report strict clear after the unchanged scientific verifier has finished.

The portable copy runs from tests/ladder/strict_clear. It reads original
receipts only; scientific reward, progress and horizon are never calculated.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import sys

if __package__:
    from .clear_policy import LEVELS, POLICY_SHA256, POLICY_VERSION, evaluate_strict_clear, get_task_policy
else:
    # Isolated Python excludes the script directory. This trusted upload is the
    # complete import boundary; candidate paths never enter the module search.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from clear_policy import LEVELS, POLICY_SHA256, POLICY_VERSION, evaluate_strict_clear, get_task_policy


Number = int | float
SESSION_ROOT = Path("/run/climb-strict-clear")
_MISSING_RAW = {
    "compact_protein_monomer_distogram": "distogram CE is only retained after display rounding to 4 decimals",
    "protein_inv_fold": "two-pool composite is only retained after display rounding to 6 decimals",
    "unconditional_crystal_generation": "raw SUN macro is only retained after display rounding to 6 decimals",
    "mlp": "raw BPB enters the old reward before display rounding to 5 decimals",
    "covariate_shift_conditional_independence_testing": "candidate and live rung metrics are only retained after display rounding to 6 decimals",
    "model_x_conditional_randomization_test": "candidate and live rung metrics are only retained after display rounding to 6 decimals",
    "constellaration": "raw final_score is only retained after display rounding to 9 decimals",
    "lindblad_trajectory_mps": "raw 50-panel mean is only retained after display rounding to 6 decimals; q95 targets are not references",
}
_DETAIL_METRICS = {
    "phase_space_sampling": "eps_0001",
    "chip_design_flow_optimization": "hypervolume",
    "chip_design_microarchitecture_optimization": "score",
    "fast_hadamard_transform": "candidate_metric",
    "fp8_moe": "candidate_metric",
    "muon_orthogonalization": "candidate_metric",
    "sparse_paged_attention": "candidate_metric",
    "linear_attention": "bpb_test",
    "optimizer_recipe": "bpb_test",
    "residual_connection": "bpb_test",
    "conformal_selection": "agent_metric",
    "sparse_linear_programming": "metric",
    "diffusion_fast_sampling": "agent_metric",
    "gaussian_surface_recon": "agent_metric",
    "dfa_optimization": "agent_metric",
}
_DETAIL_REFERENCES = {
    "chip_design_flow_optimization", "fast_hadamard_transform", "fp8_moe",
    "muon_orthogonalization", "sparse_paged_attention", "conformal_selection",
    "gaussian_surface_recon",
}
_LIVE_REFERENCES = {"high_dimensional_inference", "subgraph_discovery"}
_META_ELIGIBILITY = {
    "chip_design_flow_optimization", "chip_design_microarchitecture_optimization",
    "convex_quadratic_optimization", "nonconvex_optimization", "conditional_independence_testing",
    "conformal_selection", "subgraph_discovery", "sparse_linear_programming",
    "linear_attention", "optimizer_recipe", "residual_connection", "mlp",
    "speculative_decoding", "diffusion_fast_sampling", "gaussian_surface_recon",
    "generalizable_iqa",
}
_KERNELS = {"fast_hadamard_transform", "fp8_moe", "muon_orthogonalization", "sparse_paged_attention"}


def _number(value: object) -> Number | None:
    if type(value) not in (int, float):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        return None


def _all_gates(*gates: bool | None) -> bool | None:
    if False in gates:
        return False
    return True if all(value is True for value in gates) else None


def _private_session() -> dict:
    if os.geteuid() != 0 or SESSION_ROOT.is_symlink():
        raise PermissionError("Final reporting requires its root-owned private session")
    for path, mode in ((SESSION_ROOT, 0o700), (SESSION_ROOT / "session.json", 0o600)):
        stat = path.stat()
        if stat.st_uid != 0 or stat.st_mode & 0o777 != mode or path.is_symlink():
            raise PermissionError("Unsafe final-report session permissions")
    return json.loads((SESSION_ROOT / "session.json").read_text())


def emit_raw_inputs(
    source: str, candidate: Number | None, references: dict, *, valid: bool, eligible: dict,
) -> None:
    """Called only at an approved final producer boundary, never feedback.

    Neither the destination nor source identity is supplied by the candidate.
    A fresh root-only session authenticates the outer final wrapper and the
    exact installed reporting successor. Failure leaves science unchanged;
    its caller reports the emission error and the outer adapter marks missing.
    """
    session = _private_session()
    source_path = Path(source).resolve()
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if (not secrets.compare_digest(os.environ.get("CLIMB_STRICT_CLEAR_FINAL", ""), session["token"])
            or str(source_path) != session["source_path"]
            or digest != session["source_sha256"]
            or session["clear_policy_sha256"] != POLICY_SHA256):
        raise PermissionError("Unauthenticated final reporting producer")
    payload = {"schema_version": "climb.clear-raw/v1", "task": session["task"],
        "run_id": session["run_id"], "source_path": str(source_path), "source_sha256": digest,
        "clear_policy_sha256": POLICY_SHA256, "adapter_source_sha256": session["adapter_source_sha256"],
        "candidate": _number(candidate),
        "references": {level: _number(references.get(level)) for level in LEVELS},
        "valid": valid is True, "eligible": {level: eligible.get(level) is True for level in LEVELS}}
    path = SESSION_ROOT / "raw.json"
    with path.open("x", encoding="utf-8") as stream:
        os.chmod(path, 0o600)
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _copy_checked(source: Path, target: Path, digest: str) -> None:
    if source.is_symlink() or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Trusted reporting payload byte mismatch: {source.name}")
    if target.is_symlink() or any(parent.is_symlink() for parent in target.parents):
        raise ValueError("Reporting destination must not traverse symlinks")
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = target.stat().st_mode & 0o777 if target.exists() else 0o600
    temporary = target.with_name(target.name + ".strict-clear-copy")
    with temporary.open("xb") as stream:
        stream.write(source.read_bytes())
    temporary.chmod(mode)
    temporary.replace(target)


MODEL_X = "tasks/statistics_optimization/model_x_conditional_randomization_test"
# Independent of the co-delivered catalog and manifest. Rotate only when the
# reviewed public signature and science table is replaced by the release owner.
_MODEL_X_APPROVAL_SHA256 = "f78e2f797b714d3af2b7f9f8eb0902ebb672881ef8cae8a61ec07601c6d3182d"


_MODEL_X_PROTECTED_SUCCESSORS = {
    "_solution/L3/candidate.py": (
        "a07414a1cc48797977c75987354b95afe3b0710006c2b16c456a7c93c63d3324",
        "0852ca1189e0b79e87be7586d98633f1faba0770636c1de0f23bcb89659f8346", 4931),
    "_handout/config.yaml": (
        "d21098a28b4fbfebf6925ec37cb99406ae84443c812d33095dc8be63ff6e937f",
        "53699691b516af45d4b003fc5d22d8befb9940ceca5b82dd41cc1191079cecc5", 41),
    "_handout/interface.py": (
        "b44d0da2cae4a344df39950fae255213c12a371a880fa3f86257b5929a9aa79b",
        "1834118c2eb715e0bd6f8a8cb811254613bcd58c1b2018911cf30f315f056895", 15724),
    "_handout/metrics.py": (
        "079f2f00ce56875284be2bf1a7f3eeddf9b68164af8d51badc600d15da58b587",
        "8858d87b051d20d7c6621aec51ffb9016f8c0430f9895d7813fbbbe9eb16602f", 13272),
    "_handout/problem_description.txt": (
        "0d1a7a619cdf3d3b622afae85c1518ea0d0800ae935ed1b3befddc028340f87f",
        "3878f6fd33296b3f867edb6f1701a49413fea5717379dd4504c13ddab20c895e", 1625),
    "_handout/simulator.py": (
        "df32bb1549b8ee68582402fdeec22341cbbc195bb4f3f661c93d8de4ab26b940",
        "39c5dc169c2610dceaece8e78c14698d35c9e3862a81b1a3476cc2516cc47eb0", 10710),
    "_solution/L2/candidate.py": (
        "c9981129092ecb2050d9919385a775a712678f2201af717f30f43daa2f622e24",
        "556a3babf34ca25e4f61291d557721a2220a82e8449b2d34a09de1a28557f7c2", 7286),
    "hidden_generator.py": (
        "a863bce467f8b2680768fb3c08b3e49a7214a9758259edd3ac600d3f57cc222c",
        "e8a1675388ea396773c28e3193f1af3157ea34b4d6669cd671cb03b6e7a7a44d", 17877),
    "pipeline/step_3_scorer.py": (
        "be20a65d863b8a29466a0c9eee28a845f9f607ac39babe8de67e1de90da45b33",
        "66e2ddcc9e533196f510251cf9fea98894ee60b67733d92fcc43f5eb60867757", 3029),
    "validity_reference.json": (
        "1ac2b684eeb744cd57f519e81e2802bb5931d732e8f6c451edea4c9b5036ff27",
        "d34dfbbe53f98a02c8c5f395bf6be012d831c52cbc7996f85f89ac4f36cdd53c", 13842),
}


def model_x_science_files(accepted: dict) -> dict[str, dict]:
    """Bind the exact reviewed successors beside the accepted historical rows."""
    successors = accepted.get("protected_science_successors", {})
    rows = {row["path"]: row for row in accepted["protected_science_files"]}
    if len(rows) != 20 or len(accepted["protected_science_files"]) != 20:
        raise ValueError("Model-X requires twenty distinct protected science files")
    if set(successors) != set(_MODEL_X_PROTECTED_SUCCESSORS) or not set(successors).issubset(rows):
        raise ValueError("Model-X protected science successors differ from the reviewed changes")
    for name, (prior, current, size) in _MODEL_X_PROTECTED_SUCCESSORS.items():
        successor = successors[name]
        if (rows[name]["sha256"] != prior or successor.get("original_sha256") != prior
                or successor.get("current_sha256") != current or successor.get("current_bytes") != size
                or not successor.get("applicability")):
            raise ValueError("Model-X protected science successor has a different preimage or current binding")
        rows[name] = {"path": name, "sha256": current, "bytes": size}
    return rows


def _model_x_bytes(tests: Path, row: dict, label: str) -> bytes:
    name = row["path"]
    path = tests / name
    if (Path(name).is_absolute() or ".." in Path(name).parts or Path(name).as_posix() != name
            or path.is_symlink() or any(p.is_symlink() for p in path.parents)
            or not path.is_file() or path.stat().st_size != row["bytes"]
            or hashlib.sha256(raw := path.read_bytes()).hexdigest() != row["sha256"]):
        raise ValueError(f"Model-X {label} mismatch: {name}")
    return raw


def _model_x_approval(catalog: dict) -> dict:
    # Historical replays use the original spec and its thirteen signed files.
    # Bind both sets of hashes for the current spec and install only its own set.
    accepted = catalog.get("model_x_accepted_metadata")
    current = catalog.get("model_x_metadata_successor") if MODEL_X in _FEEDBACK_SPEC_SUCCESSORS else None
    identity = accepted if current is None else [accepted, current]
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != _MODEL_X_APPROVAL_SHA256:
        raise ValueError("Model-X accepted catalog differs from its pinned identity")
    return accepted if current is None else {**accepted, "files": current}


def model_x_reporting_payload(tests: Path, spec_sha256: str, catalog: dict) -> tuple[dict | None, dict]:
    """Validate public transport bytes independently of installation and signing."""
    spec_file = tests / "ladder/spec.json"
    if spec_file.is_symlink() or any(p.is_symlink() for p in spec_file.parents) or not spec_file.is_file():
        raise ValueError("Missing Model-X reporting spec")
    raw_spec = spec_file.read_bytes()
    if hashlib.sha256(raw_spec).hexdigest() != spec_sha256:
        raise ValueError("Model-X reporting spec differs from its pinned identity")
    gate = json.loads(raw_spec)
    if not isinstance(gate, dict):
        raise ValueError("Model-X reporting spec has inconsistent gates")
    blocked = gate.get("release_blocked") is True and gate.get("release_ready") is False
    ready = gate.get("release_blocked") is False and gate.get("release_ready") is True
    if not (blocked or ready):
        raise ValueError("Model-X reporting spec has inconsistent gates")
    accepted = _model_x_approval(catalog)
    protected = model_x_science_files(accepted)
    if blocked:
        artifacts = tests / "ladder/artifacts"
        if artifacts.is_symlink() or (artifacts.exists() and (not artifacts.is_dir() or any(artifacts.iterdir()))):
            raise ValueError("Blocked Model-X export must not carry release artifacts")
    for row in protected.values():
        _model_x_bytes(tests, row, "protected science source")
    if blocked:
        return None, {}
    rows = accepted["files"]
    names = {row["path"] for row in rows}
    if len(rows) != 13 or len(names) != 13 or "ladder/spec.json" not in names:
        raise ValueError("Model-X requires thirteen distinct accepted metadata files")
    payload = {row["path"]: _model_x_bytes(tests, row, "accepted metadata source") for row in rows}
    return accepted, payload


def install_accepted_metadata(bundle: Path, tests_dir: Path, *, prehealth: bool = False) -> dict:
    """Install the self-contained, previously accepted Model-X13 payload.

    This checks the exact20 current science files, their accepted historical
    applicability mapping, and the unchanged private panel pin. The caller
    still owns native healthcheck and the original signed-metadata acceptance
    check. This API makes no task imports and asserts no new acceptance.
    """
    manifest = _bundle_binding(bundle)
    accepted = manifest.get("accepted_metadata")
    if accepted is None:
        return {}
    if (os.geteuid() != 0 or tests_dir.is_symlink() or tests_dir.stat().st_uid != 0
            or tests_dir.stat().st_mode & 0o022):
        raise PermissionError("Accepted metadata requires a protected root-owned grader")
    if prehealth and Path("/run/task/loop-test.sock").exists():
        raise ValueError("Model-X accepted metadata must precede native healthcheck")
    for row in model_x_science_files(accepted).values():
        _model_x_bytes(tests_dir, row, "protected science")
    pin = accepted["private_panel_pin"]
    _model_x_bytes(tests_dir, dict(pin, path=pin["install_path"]), "private panel pin")
    ready = all((tests_dir / row["path"]).is_file()
                and not (tests_dir / row["path"]).is_symlink()
                and hashlib.sha256((tests_dir / row["path"]).read_bytes()).hexdigest() == row["sha256"]
                for row in accepted["files"])
    if not ready and Path("/run/task/loop-test.sock").exists():
        raise ValueError("Model-X accepted metadata must precede native healthcheck")
    # The original gate spec is copied last, as in the accepted delivery.
    ordered = sorted(accepted["files"], key=lambda row: row["path"] == "ladder/spec.json")
    for row in ordered:
        if not ready:
            _copy_checked(bundle / "accepted_metadata" / row["path"], tests_dir / row["path"], row["sha256"])
    return {row["path"]: row["sha256"] for row in ordered}


def _reset_private_session() -> None:
    # Discard every previous invocation before validating or installing this
    # one. A failed prepare can never leave an authenticated stale raw input.
    if os.geteuid() == 0:
        if SESSION_ROOT.is_symlink():
            raise PermissionError("Private reporting root must not be a symlink")
        if SESSION_ROOT.exists():
            if SESSION_ROOT.stat().st_uid != 0:
                raise PermissionError("Unsafe private reporting root ownership")
            shutil.rmtree(SESSION_ROOT)


def prepare_native_run(bundle: Path, tests_dir: Path, log_dir: Path) -> str:
    """Deliver reviewed producer bytes before the original protected entry.

    Return an authentication token to the final shell's private substitution.
    Only producer tasks need this root-only operation. No scientific source is
    executed, transformed, or interpreted by this COPY overlay.
    """
    _reset_private_session()
    manifest = _bundle_binding(bundle)
    producer = manifest.get("producer")
    if producer is None:
        return ""
    if (os.geteuid() != 0 or tests_dir.is_symlink() or tests_dir.stat().st_uid != 0
            or tests_dir.stat().st_mode & 0o022):
        raise PermissionError("Reporting overlay requires the protected root-owned grader")
    if tests_dir.resolve() != Path(manifest["scientific_grader_dir"]).resolve():
        raise ValueError("Reporting overlay must target the declared scientific grader")
    accepted = install_accepted_metadata(bundle, tests_dir)
    source = tests_dir / producer["path"]
    installed = hashlib.sha256(source.read_bytes()).hexdigest()
    if installed not in (producer["original_sha256"], producer["producer_sha256"]):
        raise ValueError("Installed producer is neither approved baseline nor exact reporting successor")
    for name, digest in manifest["scientific_files"].items():
        expected = producer["producer_sha256"] if name == producer["path"] else digest
        if name != producer["path"] and hashlib.sha256((tests_dir / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Installed scientific source differs from the reporting binding: {name}")
    _copy_checked(bundle / "producer.py", source, producer["producer_sha256"])
    SESSION_ROOT.mkdir(mode=0o700)
    for name in ("clear_native.py", "clear_policy.py", "clear_policy.json"):
        _copy_checked(bundle / name, SESSION_ROOT / name, manifest["files"][name])
    token = secrets.token_hex(32)
    session = {"task": manifest["task"], "token": token, "run_id": secrets.token_hex(16),
        "source_path": str(source.resolve()), "source_sha256": producer["producer_sha256"],
        "source_before_sha256": installed,
        "source_after_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "accepted_metadata": accepted,
        "clear_policy_sha256": POLICY_SHA256, "log_dir": str(log_dir.resolve()),
        "adapter_source_sha256": manifest["files"]["clear_native.py"]}
    session_path = SESSION_ROOT / "session.json"
    with session_path.open("x", encoding="utf-8") as stream:
        os.chmod(session_path, 0o600)
        stream.write(json.dumps(session) + "\n")
    delivery = {key: value for key, value in session.items() if key != "token"}
    _write_json(log_dir / "clear_delivery.json", delivery)
    return token


def _authenticated_raw(task: str, tests_dir: Path, log_dir: Path, reader: _Receipts) -> Path | None:
    try:
        session = _private_session()
        path = SESSION_ROOT / "raw.json"
        stat = path.stat()
        if path.is_symlink() or stat.st_uid != 0 or stat.st_mode & 0o777 != 0o600:
            raise PermissionError("Unsafe raw receipt permissions")
        raw = json.loads(path.read_text())
        for key in ("task", "run_id", "source_path", "source_sha256", "clear_policy_sha256", "adapter_source_sha256"):
            if raw[key] != session[key]:
                raise ValueError(f"Raw receipt session mismatch: {key}")
        source = Path(session["source_path"])
        if (raw.get("schema_version") != "climb.clear-raw/v1" or session["task"] != task
                or session["clear_policy_sha256"] != POLICY_SHA256
                or session["log_dir"] != str(log_dir.resolve())
                or source.parent != tests_dir.resolve()
                or hashlib.sha256(source.read_bytes()).hexdigest() != session["source_sha256"]
                or hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != session["adapter_source_sha256"]):
            raise ValueError("Raw receipt source, task, adapter or policy binding mismatch")
        return path
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reader.unavailable["candidate"] = f"authenticated exact producer receipt unavailable: {type(exc).__name__}"
        return None


@dataclass(frozen=True)
class NativeInputs:
    task: str
    candidate: Number | None
    references: dict[str, Number | None]
    valid: bool | None
    eligible: dict[str, bool | None]
    observations: dict[str, dict]
    unavailable: dict[str, str]


class _Receipts:
    def __init__(self) -> None:
        self.documents: dict[Path, tuple[dict, str] | None] = {}
        self.observations: dict[str, dict] = {}
        self.unavailable: dict[str, str] = {}

    def value(self, path: Path, pointer: str, label: str) -> object:
        if path not in self.documents:
            try:
                raw = path.read_bytes()
                document = json.loads(raw)
                if not isinstance(document, dict):
                    raise ValueError("receipt is not a JSON object")
                self.documents[path] = document, hashlib.sha256(raw).hexdigest()
            except (OSError, ValueError) as exc:
                self.documents[path] = None
                self.unavailable[label] = f"{path}: {type(exc).__name__}"
        loaded = self.documents[path]
        if loaded is None:
            self.unavailable.setdefault(label, f"receipt unavailable: {path}")
            return None
        document, digest = loaded
        value: object = document
        for key in pointer.strip("/").split("/"):
            if not isinstance(value, dict) or key not in value:
                self.unavailable[label] = f"missing original field {path}#{pointer}"
                return None
            value = value[key]
        # Only selected public scalars are included, never whole private audits.
        scalar = value if type(value) in (str, bool) else _number(value)
        self.observations[label] = {"path": str(path), "sha256": digest, "pointer": pointer,
                                    "value": scalar}
        return value

    def number(self, path: Path, pointer: str, label: str) -> Number | None:
        value = _number(self.value(path, pointer, label))
        if value is None:
            self.unavailable.setdefault(label, f"missing or nonfinite numeric input {path}#{pointer}")
            self.observations.get(label, {}).update(value=None)
        return value

    def gate(self, path: Path, pointer: str, label: str, *, expected: object = True) -> bool | None:
        value = self.value(path, pointer, label)
        if value is None:
            return None
        if type(expected) is bool:
            if type(value) not in (bool, int, float) or value not in (0, 1):
                self.unavailable[label] = f"invalid original boolean gate {path}#{pointer}"
                return None
            return bool(value) is expected
        return type(value) is type(expected) and value == expected


def read_native_inputs(
    task: str, *, log_dir: Path, tests_dir: Path, grader_dir: Path,
) -> NativeInputs:
    """Read actual old ladder inputs and gates without importing a task.

    ``tests_dir`` is the scientific grader root, containing its unchanged
    test.sh, not the outer reporting-tests directory. ``grader_dir`` locates
    protected final-evaluation receipts (Micro uses /opt/task_grader/noc/tests).
    Missing exact inputs are explicit; displayed points are never substitutes.
    """
    policy = get_task_policy(task)
    canonical = policy["original_spec"]["path"].removesuffix("/tests/ladder/spec.json")
    name = canonical.rsplit("/", 1)[-1]
    reader = _Receipts()
    detail = log_dir / "reward_detail.json"
    reward = log_dir / "reward.json"
    candidate = None
    references: dict[str, Number | None] = dict.fromkeys(LEVELS)
    valid = (reader.gate(detail, "/correctness", "valid") if name not in {
        "molecular_activity_prediction", "chip_design_microarchitecture_optimization"} else None)
    refs_ready: bool | None
    if name in {"compact_protein_monomer_distogram", "diffusion_fast_sampling", "gaussian_surface_recon", "generalizable_iqa", "dfa_optimization", "conformal_selection"}:
        refs_ready = reader.gate(detail, "/reference_failed", "references_ready", expected=False)
    elif name == "chip_design_microarchitecture_optimization":
        valid = reader.gate(detail, "/evaluation_completed", "valid")
        refs_ready = reader.gate(detail, "/reference_failed", "references_ready", expected=False)
    elif name == "molecular_activity_prediction":
        valid = reader.gate(grader_dir / "last_reward_details.json", "/status", "valid", expected="ok")
        refs_ready = valid
        failure_path = grader_dir / "last_failure.json"
        if valid is None and failure_path.is_file():
            failure = reader.value(failure_path, "/status", "scientific_failure")
            if isinstance(failure, str) and failure:
                valid = False
    else:
        refs_ready = reader.gate(detail, "/refs_available", "references_ready")

    if name in _MISSING_RAW:
        reader.unavailable["candidate"] = _MISSING_RAW[name] + "; authenticated final receipt missing"
    elif name in _DETAIL_METRICS:
        candidate = reader.number(detail, "/" + _DETAIL_METRICS[name], "candidate")
    elif name == "molecular_activity_prediction":
        candidate = reader.number(reward, "/r2", "candidate")
    elif name in {"convex_quadratic_optimization", "nonconvex_optimization"}:
        candidate = reader.number(grader_dir / "private/last_evaluation.json", "/metric", "candidate")
    elif name == "conditional_independence_testing":
        receipt = grader_dir / "private/final-evaluation.json"
        candidate = reader.number(receipt, "/score/metric", "candidate")
        valid = _all_gates(valid, reader.gate(receipt, "/status", "candidate_receipt_complete", expected="complete"))
    elif name == "speculative_decoding":
        candidate = reader.number(log_dir / "evaluation/tau.json", "/tau_macro", "candidate")
    elif name == "generalizable_iqa":
        candidate = reader.number(log_dir / "scoring_receipt.json", "/metrics/agent_metric", "candidate")
    elif name in {"high_dimensional_inference", "subgraph_discovery"}:
        displayed = reader.number(detail, "/agent_metric", "candidate_branch")
        if displayed is not None:
            candidate = reader.number(detail, "/utility", "candidate") if displayed > 0 else 0.0
            if displayed <= 0:
                reader.observations["candidate"] = {**reader.observations["candidate_branch"], "value": 0.0,
                    "reconstruction": "zero branch; positive metric floor is 0.10 (HDI) or 0.05 (Subgraph), above round9 resolution"}
    else:
        raise ValueError(f"No native receipt route for {canonical}")

    # Candidate correctness is the original final composite gate. Reference
    # availability is its original composite gate, including release/binding.
    # Kernel monotonicity and horizon diagnostics intentionally do not enter it.
    if name in _DETAIL_REFERENCES:
        for level in LEVELS:
            loaded = reader.documents.get(detail)
            if name == "conformal_selection" and loaded is not None and f"{level}_metric" not in loaded[0]:
                # This original failure branch omits metrics after load_release
                # has validated its fixed precomputed values. reference_failed
                # retains that branch's actual release-validation decision.
                references[level] = reader.number(tests_dir / "ladder" / level / "meta.yaml",
                    "/score/value", f"reference_{level}")
            else:
                references[level] = reader.number(detail, f"/{level}_metric", f"reference_{level}")
    elif name in _LIVE_REFERENCES:
        for level in LEVELS:
            references[level] = reader.number(log_dir / "ladder_rerun_receipt.json",
                f"/references/{level.upper()}/metric", f"reference_{level}")
    elif name == "sparse_linear_programming":
        receipt = log_dir / "references/rerun.json"
        refs_ready = _all_gates(refs_ready, reader.gate(receipt, "/complete", "reference_receipt_complete"))
        for level in LEVELS:
            references[level] = reader.number(receipt, f"/scores/{level.upper()}", f"reference_{level}")
    elif name in {"covariate_shift_conditional_independence_testing", "model_x_conditional_randomization_test"}:
        for level in LEVELS:
            reader.unavailable[f"reference_{level}"] = "exact same-run reference not retained; historical calibration is not its replacement"
    else:
        # Lindblad score.value is its true signed mean. Its attributes contain
        # different q95 clear targets used only by the unchanged old scorer.
        for level in LEVELS:
            references[level] = reader.number(tests_dir / "ladder" / level / "meta.yaml",
                "/score/value", f"reference_{level}")

    eligible: dict[str, bool | None] = {}
    for level in LEVELS:
        meta = tests_dir / "ladder" / level / "meta.yaml"
        eligible[level] = refs_ready
        if name in _META_ELIGIBILITY:
            declared = reader.gate(meta, "/score/eligible", f"eligible_{level}")
            eligible[level] = _all_gates(eligible[level], declared)
        if name in _KERNELS:
            # Successful kernels omit release_blocked when false in three of
            # four writers. Their unchanged spec defines that gate explicitly.
            spec = tests_dir / "ladder/spec.json"
            blocked = reader.gate(spec, "/release_blocked", "release_open", expected=False)
            eligible[level] = _all_gates(eligible[level], blocked)
            if name in {"fast_hadamard_transform", "muon_orthogonalization"}:
                gates = reader.value(spec, "/release_gates", "release_gates")
                if isinstance(gates, dict):
                    eligible[level] = _all_gates(eligible[level], all(gates.values()))
            loaded = reader.documents.get(detail)
            if loaded is not None and "release_blocked" in loaded[0]:
                eligible[level] = _all_gates(eligible[level], reader.gate(
                    detail, "/release_blocked", "reported_release_open", expected=False))
    if name in {"diffusion_fast_sampling", "gaussian_surface_recon", "generalizable_iqa", "dfa_optimization"}:
        loaded = reader.documents.get(detail)
        if loaded is not None and loaded[0].get("l3_pending") in (True, 1):
            eligible["l3"] = False
            reader.observations["l3_pending"] = {"path": str(detail), "sha256": loaded[1],
                "pointer": "/l3_pending", "value": loaded[0]["l3_pending"]}
    if name == "constellaration":
        count = reader.number(detail, "/refs_signed_count", "reference_prefix_count")
        for index, level in enumerate(LEVELS, 1):
            active = None if count not in (0, 1, 2, 3) else index <= count
            eligible[level] = _all_gates(eligible[level], active)
    if name in _MISSING_RAW:
        raw = _authenticated_raw(canonical, tests_dir, log_dir, reader)
        if raw is not None:
            for key in ("run_id", "source_path", "source_sha256", "clear_policy_sha256", "adapter_source_sha256"):
                reader.value(raw, "/" + key, "producer_" + key)
            candidate = reader.number(raw, "/candidate", "candidate")
            if candidate is not None:
                reader.unavailable.pop("candidate", None)
            valid = _all_gates(valid, reader.gate(raw, "/valid", "producer_valid"))
            for level in LEVELS:
                references[level] = reader.number(raw, f"/references/{level}", f"reference_{level}")
                if references[level] is not None:
                    reader.unavailable.pop(f"reference_{level}", None)
                raw_eligible = reader.gate(raw, f"/eligible/{level}", f"producer_eligible_{level}")
                eligible[level] = (_all_gates(refs_ready, raw_eligible)
                                   if name != "unconditional_crystal_generation" else raw_eligible)
    return NativeInputs(canonical, candidate, references, valid, eligible,
                        reader.observations, reader.unavailable)


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


_FEEDBACK_SPEC_SUCCESSORS = {
    "tasks/simulation/constellaration": (
        "98e364ee06f4c744e4d0e7492dc868df34c466bd2003dd89f05e6ddfc9c618fb",
        "8394aff87404a56effaf0f40a64bc29b8e6f3562d69a96d8784169557f6b5b1d"),
    "tasks/ai4sci/phase_space_sampling": (
        "0062bfd2b95b377fe48c6fc1ebcc9906287eadf6a403db50976ab55f183ace5b",
        "8f541ca8bf266355ad4a66dc74fb1fba54814c5473913e1b221700488f922d68"),
    "tasks/statistics_optimization/conditional_independence_testing": (
        "63f8aa5c635bb72b8223774af584c2ad51360b2b58319f5584d0b6ae38610051",
        "c2d788cf3bd741f4766b4e4711bfd91a575de83146b4f0b795a5c82f208da60b"),
    "tasks/statistics_optimization/conformal_selection": (
        "8c65a6cdb03e6209245f0fb16abb13d6214fe1ee3a53503b55e0b9c1c2ba2e81",
        "ea864fb11cd65c95596870d865dce8815c7194b2a76a4ac67aea65405fe56828"),
    "tasks/statistics_optimization/subgraph_discovery": (
        "6d3c4eddc75cd202ebd508107374b96427407639c6328a4972a98adfde940474",
        "8663e5936be774c39c8719f0f60efdb93a385886c672d83ea8a137577c168814"),
    "tasks/statistics_optimization/sparse_linear_programming": (
        "4b36d3af9a3acc10481e1f6e071684fdc73d3a4c5d98d4b242424d7e6225f072",
        "08a8aceef8eff90ccd7bd5897f778bf22c57b1bb88889a8f4c0d9cf4c1b7c4cf"),
    "tasks/statistics_optimization/high_dimensional_inference": (
        "a6101dda58823e13227f31897d3b8d77b1cadd005e719e05056f82d9cfe7c13a",
        "e2e42c2c78392d47ab9567729484012c16cb4425adebe1943cb4d85742155d9c"),
    "tasks/statistics_optimization/nonconvex_optimization": (
        "7fa4e40e05645b02f95472af0e451112e8d9529083c48faa004523665f8d23e5",
        "1776e9b99ff34f6c55946757de23f112a41f4c2a625bde1a8e4d5fed09f62b54"),
    "tasks/ee/chip_design_microarchitecture_optimization": (
        "43865140d30b0a970fe9e0075daefa60f5a1710f1d9949f9e7a0f7032f77ec85",
        "a9b698abe4eea0eac6f81600f326d0d8e68b8ded1f27a0fffff69c61f16c404e"),
    "tasks/ee/chip_design_flow_optimization": (
        "3cdb350801046a3a559f0da839f969297f156a06a56663f126caf0363565b86e",
        "07a54cb1041c61cc67949b6c4433bd710117ee0b5eb42f29becb4de62f659868"),
    "tasks/kernel_cuda/fast_hadamard_transform": (
        "e53b6444a817b5da29a2d623404c0d4b25cb5df358ea1d27590dfbf813d42ab4",
        "0806e3bcd39b73d438e117582c0dbc5e24c2fb8504ac0c9647b6c9d9c6578588"),
    "tasks/kernel_cuda/fp8_moe": (
        "8700bf7e4616f3aa7aa456ff5caf9b38c943e678a59a036a053884308affbfd2",
        "0c39ea42460e1dfad4031c75fae98a8412d561eb12b279a4e35b3071f55215a5"),
    "tasks/kernel_cuda/muon_orthogonalization": (
        "651849ee597c1a20cc89917bb5437a0232026980fc0e2deae71883d4f4ee4d89",
        "79ace7ee1454c20746162384f76e0dab69989beb3ca1bb2f0195522dfe753991"),
    "tasks/kernel_cuda/sparse_paged_attention": (
        "12c053d04e160f556c5e4bc05b95df4fbe84baa3cd5d65ec4e206d3b2cc35e3d",
        "f648ae3709c45c78fa0bcb5c7c7dca32c5cf5cfa444f76cb2b983ca49625160c"),
    "tasks/large_language_models/linear_attention": (
        "259116752f9ffd1d282490e612e1df063ed4478b66759d2045ab57985449c905",
        "c9603bcfaecbb11eb5f8d61b0d59b3818218257609eb9b69fb3a71c45c5ec131"),
    "tasks/large_language_models/mlp": (
        "def8c67a3650ba47aa6666e400ce00b74e9d76f832860b796f7667f883a28799",
        "05f0a3d99f369f29bc48f23a7cbac786f57928470a8249cc0fe74269ec6cadab"),
    "tasks/large_language_models/optimizer_recipe": (
        "90a57b74a16f1b49cc44bfb8cd8d94f8073881013263d7c8dce4eb3329b7d69f",
        "07cfd2d8a7f478ca3625211bd1d729003ce8f44a0a2aa056951a13540e8947c7"),
    "tasks/large_language_models/residual_connection": (
        "f9ee957736e7c41df1a379bd3cc84ffabf7e022ba3a347cbd632ccb64ed84b00",
        "a2b3032708e6604ec20dcf2ef281cf46a071986101e204c7375ba32527323ee8"),
    "tasks/large_language_models/speculative_decoding": (
        "98f2da1bda4aa9d1266d0dcaba575cf1e366b5c54ca83c8d6eb5d49946add656",
        "b0ac1327bd5d5a7be33c2e17276393dd6e3f8deae92912bca576fc8e2e7b1645"),
    "tasks/ai4sci/unconditional_crystal_generation": (
        "801232076bb4ec24e4ade181a87a654594169d3ef1f6d4305112e04cd1d4889f",
        "bef56cda967ec4ea73237e9ac1603b0c2b6efe0885feb1a75bd62a9d2347d84b"),
    "tasks/computer_science/convex_quadratic_optimization": (
        "b1ddb23f0188301bf99684b73c97e5187f9be2287e7c632dc24e14bc1679e63e",
        "4e4086681ee5a3216b4b095179372e725b2beb9d794075c05afd22ec2e7e0860"),
    "tasks/statistics_optimization/covariate_shift_conditional_independence_testing": (
        "7f3a1d66ff8decd7413550bd824810b0d225a5f0f34a4ac9f2e3e45f4e302c25",
        "f7c92045e23514b0fe23e8fd12f74ddcfa3908a55f29d1f178639b3d549dd4f9"),
    "tasks/statistics_optimization/model_x_conditional_randomization_test": (
        "4c559f8bdc6b23a4922150535c83e620029edede4f5ef3a02cc7b63fc68ee6bf",
        "2593f8ac66cc73a490d39795873a563f8184b878d3e183e471263c4fca8cc0a8"),
    "tasks/simulation/lindblad_trajectory_mps": (
        "50d4f9b46db4d9cc67ea4470c16095afaaed1fd5e437665c335d8dd23a8667cc",
        "bc5f31aff34f9535ea1b6b6486b28e4026ffb1bdf163774176f4f2d8ef4a7c46"),
    "tasks/natural_science/dfa_optimization": (
        "30f2b07ba736637d8dcb8f621108c0d500a9c5ee9f1017703bdb33f6e3fdc2ef",
        "b281c707b2dcb1dfc461f98dfcfbc32f905a62bd8d36007687b81d892fa3c1a0"),
    "tasks/multimodal_ai/diffusion_fast_sampling": (
        "8094ababef12857877c8e1e0c2d90322dd32bfc29cd595b2c464581e2a30467f",
        "6b9e0c2262cb52ef09b2f0463b0a86d7dfe365467c22f3397e0b72456c3b7433"),
    "tasks/multimodal_ai/generalizable_iqa": (
        "072bee4ddc0d08f61a909b4ce4528e1d36516e8f17e751400c0b6cd680443872",
        "bf657b710624722236a540d3226dd57bc18a07d8438e2d937ac6df4abad35b0e"),
    "tasks/ai4sci/protein_inv_fold": (
        "ce82d6190820c73bd42aa19532aaffa04ba671efbec9bc4eba3591fb6f765c95",
        "7beed2423c08ebdcde9aba09d59172ee317326b69e654325e34c805624218636"),
    "tasks/ai4sci/compact_protein_monomer_distogram": (
        "25a48e421df60a9558f93a1f4518cda7e623c25111f8367e7bf9f9af9a2e55bb",
        "1547bed338c5678647e6daa885b450c6d253b6b5edcb62a829c0aff4a90da4be"),
    "tasks/ai4sci/molecular_activity_prediction": (
        "b29780b7ab49cf109385e07322bec63288c8680c0112215fd7f13ab41e6c8796",
        "340cfffecd77711fd3ca95b678da0087ea4fcae174079a015280037752bad378"),
}


def reporting_spec_sha256(task: str, original_sha256: str, catalog: dict) -> str:
    """Bind exact current metadata successors while retaining policy preimages."""
    feedback = catalog.get("feedback_spec_successors", {})
    expected = {name: {"original_sha256": prior, "current_sha256": current}
                for name, (prior, current) in _FEEDBACK_SPEC_SUCCESSORS.items()}
    if feedback != expected:
        raise ValueError("Feedback spec successors differ from the frozen task bindings")
    if task in expected:
        if original_sha256 != expected[task]["original_sha256"]:
            raise ValueError("Feedback spec successor has a different policy preimage")
        return expected[task]["current_sha256"]
    if task != "tasks/multimodal_ai/gaussian_surface_recon":
        return original_sha256
    successor = {
        "original_sha256": "0093cdb0bd8c1619b6656643f11fb579f295825011246e7f6603c273704b02c5",
        "current_sha256": "54a913b8aba81bf296036c0fdb79e1b60c91db6d636f8ca8cbdd6700c5d7c199",
    }
    if original_sha256 != successor["original_sha256"] or catalog["gaussian_spec_successor"] != successor:
        raise ValueError("Gaussian spec successor differs from the frozen task binding")
    return successor["current_sha256"]


def _bundle_binding(bundle: Path) -> dict:
    manifest = json.loads((bundle / "reporting_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "climb.strict-clear-reporting/v1":
        raise ValueError("Unrecognized strict-clear reporting bundle")
    policy = get_task_policy(manifest["task"])
    canonical = policy["original_spec"]["path"].removesuffix("/tests/ladder/spec.json")
    if (manifest["task"] != canonical or manifest["clear_policy"] != POLICY_VERSION
            or manifest["clear_policy_sha256"] != POLICY_SHA256
            or manifest["original_spec_sha256"] != policy["original_spec"]["sha256"]
            or not Path(manifest["scientific_grader_dir"]).is_absolute()):
        raise ValueError("Reporting task, policy or scientific identity mismatch")
    files = manifest["files"]
    required = {"clear_native.py", "clear_policy.py", "clear_policy.json", "scientific-test.sh"}
    micro = canonical.endswith("/chip_design_microarchitecture_optimization")
    if not micro:
        required.add("clear_reporting_sources.json")
    if "producer" in manifest:
        required.add("producer.py")
    if "accepted_metadata" in manifest:
        if canonical != MODEL_X:
            raise ValueError("Unexpected accepted metadata for this task")
        trusted = _model_x_approval(json.loads(Path(__file__).with_name("clear_reporting_sources.json").read_text()))
        if manifest["accepted_metadata"] != trusted:
            raise ValueError("Accepted metadata differs from the canonical source binding")
        required.update("accepted_metadata/" + row["path"] for row in trusted["files"])
    if not isinstance(files, dict) or set(files) != required:
        raise ValueError("Incomplete or undeclared reporting payload")
    if micro and ("producer" in manifest or "accepted_metadata" in manifest
                  or manifest["scientific_grader_dir"] != "/opt/task_grader/noc/tests"):
        raise ValueError("Micro reporting bundle has an invalid scientific boundary")
    actual = set()
    for path in bundle.rglob("*"):
        if path.is_symlink():
            raise ValueError("Reporting payload must not contain symlinks")
        if path.is_file():
            actual.add(path.relative_to(bundle).as_posix())
        elif not path.is_dir():
            raise ValueError("Reporting payload must contain regular files")
        elif not any(Path(name).is_relative_to(path.relative_to(bundle)) for name in required):
            raise ValueError("Undeclared reporting payload directory")
    if actual != required | {"reporting_manifest.json"}:
        raise ValueError("Incomplete or undeclared reporting payload")
    for name, digest in manifest["files"].items():
        path = bundle / name
        relative = Path(name)
        if (relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name or path.is_symlink()
                or any(parent.is_symlink() for parent in path.parents)
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            raise ValueError(f"Reporting bundle byte mismatch: {name}")
    if (files["scientific-test.sh"] != manifest["scientific_files"]["test.sh"]
            or files["clear_policy.json"] != POLICY_SHA256
            or files["clear_policy.py"] != hashlib.sha256(Path(__file__).with_name("clear_policy.py").read_bytes()).hexdigest()
            or files["clear_native.py"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            or hashlib.sha256((bundle.parents[1] / "test.sh").read_bytes()).hexdigest() != manifest["wrapper_sha256"]):
        raise ValueError("Reporting wrapper or saved scientific shell identity mismatch")
    spec_sha256 = policy["original_spec"]["sha256"]
    if micro:
        prior, current = _FEEDBACK_SPEC_SUCCESSORS[canonical]
        if spec_sha256 != prior:
            raise ValueError("Feedback spec successor has a different policy preimage")
        spec_sha256 = current
    else:
        catalog = json.loads((bundle / "clear_reporting_sources.json").read_text())
        if catalog.get("schema_version") != "climb.clear-reporting-sources/v1":
            raise ValueError("Unrecognized reporting source catalog")
        if manifest.get("producer") != catalog["producers"].get(canonical):
            raise ValueError("Reporting producer differs from the canonical source binding")
        spec_sha256 = reporting_spec_sha256(canonical, spec_sha256, catalog)
        if canonical == MODEL_X:
            source = Path(__file__).with_name("clear_reporting_sources.json")
            if files[source.name] != hashlib.sha256(source.read_bytes()).hexdigest():
                raise ValueError("Model-X reporting catalog differs from the canonical source")
            accepted, payload = model_x_reporting_payload(bundle.parents[1], spec_sha256, catalog)
            if accepted is None and "accepted_metadata" in manifest:
                raise ValueError("Blocked Model-X export must not deliver accepted metadata")
            if manifest.get("accepted_metadata") != accepted:
                raise ValueError("Accepted metadata differs from the canonical source binding")
            for name, raw in payload.items():
                if files["accepted_metadata/" + name] != hashlib.sha256(raw).hexdigest():
                    raise ValueError(f"Model-X accepted metadata payload mismatch: {name}")
    expected_science = {"test.sh", "verify.py", "ladder/spec.json"}
    if "producer" in manifest:
        expected_science.add(manifest["producer"]["path"])
        if manifest["scientific_files"][manifest["producer"]["path"]] != manifest["producer"]["producer_sha256"]:
            raise ValueError("Reporting producer scientific identity mismatch")
        for name, digest in manifest["producer"].get("source_dependencies", {}).items():
            expected_science.add(name)
            if manifest["scientific_files"].get(name) != digest:
                raise ValueError("Reporting producer dependency identity mismatch")
    if (set(manifest["scientific_files"]) != expected_science
            or manifest["scientific_files"]["ladder/spec.json"] != spec_sha256):
        raise ValueError("Reporting scientific file boundary mismatch")
    return manifest


def write_native_clear(
    task: str, *, log_dir: Path, tests_dir: Path, grader_dir: Path, science_exit: int = 0,
) -> dict:
    """Audit old output bytes, then add versioned reporting to this new run.

    Only native output directories are accepted by the caller. Historical
    results are handled by the external exporter and must never call this API.
    Exclusive audit creation prevents accidental rewriting of a prior run.
    A nonzero ``science_exit`` preserves the original output bytes and marks
    every strict comparison unavailable without reading partial measurements.
    """
    if any((log_dir / name).exists() for name in (
        "scientific_output", "clear_snapshot.json", "clear_unavailable.json")):
        raise FileExistsError("Strict-clear reporting requires a fresh native output directory")
    if science_exit:
        policy = get_task_policy(task)
        canonical = policy["original_spec"]["path"].removesuffix("/tests/ladder/spec.json")
        inputs = NativeInputs(canonical, None, dict.fromkeys(LEVELS), None,
            dict.fromkeys(LEVELS), {}, {"execution": f"original scientific entry exited with status {science_exit}"})
    else:
        inputs = read_native_inputs(task, log_dir=log_dir, tests_dir=tests_dir, grader_dir=grader_dir)
    old_reward = (log_dir / "reward.json").read_bytes()
    reward = json.loads(old_reward)
    if not isinstance(reward, dict) or _number(reward.get("reward")) is None:
        raise ValueError("Original scientific reward is missing or nonfinite")
    detail_path = log_dir / "reward_detail.json"
    old_detail = detail_path.read_bytes() if detail_path.exists() else None
    detail = json.loads(old_detail) if old_detail is not None else {}
    if not isinstance(detail, dict):
        raise ValueError("Original scientific detail is not a JSON object")
    audit = log_dir / "scientific_output"
    audit.mkdir(exist_ok=False)
    (audit / "reward.json").write_bytes(old_reward)
    if old_detail is not None:
        (audit / "reward_detail.json").write_bytes(old_detail)

    result = evaluate_strict_clear(inputs.task, inputs.candidate, inputs.references,
        valid=inputs.valid is True, eligible={level: inputs.eligible[level] is True for level in LEVELS})
    helper = Path(__file__).with_name("clear_policy.py")
    binding = {"helper_source_sha256": hashlib.sha256(helper.read_bytes()).hexdigest(),
               "adapter_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    unavailable = {}
    flags = {}
    for level in LEVELS:
        reasons = []
        if science_exit:
            reasons.append(inputs.unavailable["execution"])
        comparison = result["clear_snapshot"]["references"][level]
        reference_ready = inputs.eligible[level] is True and comparison["threshold"] is not None
        known_failure = reference_ready and inputs.valid is False
        if inputs.valid is None:
            reasons.append("original candidate validity unavailable")
        if inputs.eligible[level] is not True:
            reasons.append("original reference ineligible" if inputs.eligible[level] is False
                           else "original reference eligibility unavailable")
        if inputs.candidate is None and not known_failure:
            reasons.append(inputs.unavailable.get("candidate", "exact candidate unavailable"))
        if inputs.references[level] is None:
            reasons.append(inputs.unavailable.get(f"reference_{level}", "exact reference unavailable"))
        elif comparison["threshold"] is None:
            reasons.append(comparison["status"])
        if reasons:
            unavailable[level] = reasons
        # A known failed original gate is sufficient to rule out a clear even
        # when no metric was emitted. Unknown inputs cannot establish a clear.
        flags[f"{level}_clear"] = 0 if known_failure else None if reasons else result[f"{level}_clear"]
    report = {**result, **flags, "schema_version": "climb.clear-native/v1", "task": inputs.task,
              "science_exit_code": science_exit, "execution_status": "execution_failure" if science_exit else "completed",
              **binding, "observations": inputs.observations,
              "native_inputs": {"candidate": inputs.candidate, "references": inputs.references,
                                "valid": inputs.valid, "eligible": inputs.eligible},
              "input_diagnostics": inputs.unavailable,
              "scientific_output_sha256": {"reward.json": hashlib.sha256(old_reward).hexdigest(),
                **({"reward_detail.json": hashlib.sha256(old_detail).hexdigest()} if old_detail is not None else {})}}
    if unavailable:
        report.update(schema_version="climb.clear-native-unavailable/v1", unavailable_reasons=unavailable)
        _write_json(log_dir / "clear_unavailable.json", report)
    else:
        _write_json(log_dir / "clear_snapshot.json", report)
    public = {**flags, "clear_policy": POLICY_VERSION, "clear_policy_sha256": POLICY_SHA256,
              "clear_status": "unavailable" if unavailable else "complete"}
    if inputs.task.endswith("/molecular_activity_prediction"):
        # Harbor parses every value in this multi-key numeric mapping. Keep
        # its complete original bytes; strict flags and identity live here.
        _write_json(detail_path, {**detail, **reward, **public})
    else:
        _write_json(detail_path, {**detail, **public})
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--tests-dir", type=Path, required=True)
    parser.add_argument("--grader-dir", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--install-accepted", action="store_true")
    parser.add_argument("--prehealth", action="store_true")
    parser.add_argument("--science-exit", type=int, default=0)
    args = parser.parse_args()
    if args.prepare:
        _reset_private_session()
    if args.bundle is not None:
        manifest = _bundle_binding(args.bundle)
        if manifest["task"] != args.task:
            raise ValueError("Reporting bundle task identity mismatch")
        declared = Path(manifest["scientific_grader_dir"]).resolve()
        if args.tests_dir.resolve() != declared or args.grader_dir.resolve() != declared:
            raise ValueError("Reporting inputs must use the declared scientific grader")
        if args.install_accepted:
            install_accepted_metadata(args.bundle, args.tests_dir, prehealth=args.prehealth)
            return 0
        if args.prepare:
            print(prepare_native_run(args.bundle, args.tests_dir, args.log_dir))
            return 0
        for name, digest in manifest["scientific_files"].items():
            if hashlib.sha256((args.tests_dir / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Installed scientific source differs from the reporting binding: {name}")
        if args.science_exit and manifest.get("producer"):
            # A failed original entry cannot authorize any raw success receipt.
            (SESSION_ROOT / "raw.json").unlink(missing_ok=True)
    write_native_clear(args.task, log_dir=args.log_dir, tests_dir=args.tests_dir,
                       grader_dir=args.grader_dir, science_exit=args.science_exit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
