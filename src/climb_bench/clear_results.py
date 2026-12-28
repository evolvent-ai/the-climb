"""Derive strict clear results from explicitly selected, immutable receipts.

The input manifest names a single accepted cohort and exact source bytes. It
contains JSON pointers to actual measurements and original gate evidence; this
module neither searches experiments nor reconstructs measurements from rewards.
Policy decisions belong to :mod:`climb_bench.clear_policy`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

from . import clear_policy


INPUT_SCHEMA = "climb.clear-inputs/v1"
RESULT_SCHEMA = "climb.clear-results/v1"
LEVELS = ("l1", "l2", "l3")


class ClearResultsError(ValueError):
    """A manifest or export does not satisfy its declared provenance contract."""


class _UnavailableReceipt(ClearResultsError):
    """A correctly selected original receipt lacks the requested evidence."""


class _NumberToken(str):
    """Keep a JSON number's original spelling distinct from a JSON string."""


def _object(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise ClearResultsError(f"{label} must be an object")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ClearResultsError(f"{label} must be a nonempty string")
    return value


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _digest(value: object, label: str) -> str:
    value = _text(value, label)
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ClearResultsError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ClearResultsError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _parse(raw: bytes, *, tokens: bool = False) -> object:
    options = {"object_pairs_hook": _unique_object}
    if tokens:
        options.update(parse_float=_NumberToken, parse_int=_NumberToken,
                       parse_constant=_NumberToken)
    try:
        return json.loads(raw, **options)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ClearResultsError(f"Invalid JSON: {exc}") from exc


def _pointer(document: object, pointer: str) -> object:
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ClearResultsError("JSON pointer must be empty or start with '/'")
    value = document
    for part in pointer[1:].split("/"):
        # RFC 6901 only defines these two escape sequences.
        if "~" in part.replace("~0", "").replace("~1", ""):
            raise ClearResultsError(f"Invalid JSON pointer escape: {pointer}")
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            if not part.isdigit() or (len(part) > 1 and part[0] == "0"):
                raise ClearResultsError(f"Invalid array index: {pointer}")
            index = int(part)
            if index >= len(value):
                raise _UnavailableReceipt(f"Missing JSON pointer: {pointer}")
            value = value[index]
        elif isinstance(value, dict) and part in value:
            value = value[part]
        else:
            raise _UnavailableReceipt(f"Missing JSON pointer: {pointer}")
    return value


@dataclass(frozen=True)
class _Input:
    id: str
    path: Path
    sha256: str
    role: str
    read_path: Path
    raw: bytes

    def binding(self) -> dict:
        return {"id": self.id, "path": str(self.path), "sha256": self.sha256,
                "role": self.role}


def _inputs(manifest: dict, input_root: Path | None) -> dict[str, _Input]:
    entries = manifest.get("inputs")
    if not isinstance(entries, list) or not entries:
        raise ClearResultsError("inputs must be a nonempty array")
    inputs = {}
    for entry in entries:
        entry = _object(entry, "input")
        identity = _text(entry.get("id"), "input.id")
        if identity in inputs:
            raise ClearResultsError(f"Duplicate input id: {identity}")
        path = Path(_text(entry.get("path"), "input.path"))
        if not path.is_absolute() or ".." in path.parts:
            raise ClearResultsError(f"Input path must be absolute and normalized: {path}")
        expected = _digest(entry.get("sha256"), "input.sha256")
        read_path = input_root / path.relative_to("/") if input_root is not None else path
        raw = read_path.read_bytes()
        if _sha256(raw) != expected:
            raise ClearResultsError(f"Input hash mismatch: {path}")
        inputs[identity] = _Input(identity, path, expected,
                                  _text(entry.get("role"), "input.role"), read_path, raw)
    if not {"ledger", "catalog"} <= {entry.role for entry in inputs.values()}:
        raise ClearResultsError("Both accepted ledger and catalog bindings are required")
    return inputs


def _input(identity: object, inputs: dict[str, _Input]) -> _Input:
    identity = _text(identity, "receipt.input")
    if identity not in inputs:
        raise ClearResultsError(f"Unknown input id: {identity}")
    return inputs[identity]


def _select(receipt: dict, inputs: dict[str, _Input]) -> tuple[object, dict]:
    source = _input(receipt.get("input"), inputs)
    selectors = {name for name in ("pointer", "csv") if name in receipt}
    if len(selectors) != 1:
        raise ClearResultsError("Receipt requires exactly one JSON or CSV selector")
    if "csv" in receipt:
        selector = _object(receipt["csv"], "CSV selector")
        row, column = selector.get("row"), selector.get("column")
        if type(row) is not int or row < 0 or not isinstance(column, str):
            raise ClearResultsError("CSV selector requires a zero-based row and column name")
        rows = list(csv.DictReader(io.StringIO(source.raw.decode("utf-8"))))
        if row >= len(rows) or column not in rows[row]:
            raise _UnavailableReceipt("Missing CSV receipt selector")
        return rows[row][column], {"input": source.id, "csv": selector}
    pointer = receipt.get("pointer")
    if not isinstance(pointer, str):
        raise ClearResultsError("receipt.pointer must be a JSON pointer string")
    try:
        document = _parse(source.raw, tokens=True)
    except ClearResultsError as exc:
        raise _UnavailableReceipt(str(exc)) from exc
    value = _pointer(document, pointer)
    provenance = {"input": source.id, "pointer": pointer}
    if isinstance(value, _NumberToken):
        provenance["token"] = str(value)
    return value, provenance


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, _NumberToken)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _unavailable(reason: str) -> dict:
    return {"value": None, "unavailable_reason": reason}


def _bounds(observation: dict) -> tuple[float, float] | None:
    """Return the extreme admissible floats, never a guessed displayed point."""
    value = _finite(observation.get("value"))
    interval = observation.get("interval")
    if interval is None:
        return (value, value) if value is not None else None
    interval = _object(interval, "measurement interval")
    lower, upper = _finite(interval.get("lower")), _finite(interval.get("upper"))
    closed = (interval.get("lower_closed"), interval.get("upper_closed"))
    if (value is not None or lower is None or upper is None or lower > upper
            or any(type(flag) is not bool for flag in closed)):
        raise ClearResultsError("Invalid finite measurement interval")
    # Original ladder inputs are IEEE floats. An excluded endpoint contributes
    # its adjacent admissible float, not an epsilon applied to the policy.
    lower = lower if closed[0] else math.nextafter(lower, math.inf)
    upper = upper if closed[1] else math.nextafter(upper, -math.inf)
    if lower > upper or not math.isfinite(lower) or not math.isfinite(upper):
        raise ClearResultsError("Measurement interval contains no finite float")
    return lower, upper


def _gate(receipt: object, inputs: dict[str, _Input]) -> dict:
    """Evaluate original boolean gates from a nonempty conjunction of receipts."""
    receipt = _object(receipt, "gate receipt")
    if "unavailable_reason" in receipt:
        return _unavailable(_text(receipt["unavailable_reason"], "unavailable_reason"))
    predicates = receipt.get("all_of")
    if not isinstance(predicates, list) or not predicates:
        raise ClearResultsError("Gate requires nonempty all_of receipt predicates")
    evidence = []
    for predicate in predicates:
        predicate = _object(predicate, "gate predicate")
        comparisons = {name for name in ("equals", "greater_than") if name in predicate}
        if len(comparisons) != 1:
            raise ClearResultsError("Gate requires one scalar equals or greater_than predicate")
        comparison = comparisons.pop()
        expected = predicate[comparison]
        if isinstance(expected, (dict, list)):
            raise ClearResultsError("Gate predicate requires a scalar comparison value")
        if comparison == "greater_than" and _finite(expected) is None:
            raise ClearResultsError("greater_than requires a finite numeric threshold")
        _input(predicate.get("input"), inputs)
        try:
            selected, source = _select(predicate, inputs)
        except _UnavailableReceipt as exc:
            evidence.append({"source": {key: value for key, value in predicate.items()
                                         if key not in ("equals", "greater_than")},
                             comparison: expected, "passed": None,
                             "unavailable_reason": str(exc)})
            continue
        reason = None
        if isinstance(selected, _NumberToken):
            selected = _finite(selected)
            if selected is None:
                reason = "Nonfinite original gate value"
        if isinstance(selected, (dict, list)) or selected is None:
            reason = reason or "Original gate value is missing or nonscalar"
        if reason is None and comparison == "greater_than":
            value, threshold = _finite(selected), _finite(expected)
            if value is None or threshold is None:
                reason = "Numeric receipt branch condition is unavailable"
            passed = value > threshold if reason is None else None
        else:
            passed = selected == expected if reason is None else None
        observation = {"source": source, comparison: expected, "passed": passed}
        if reason is not None:
            observation["unavailable_reason"] = reason
        evidence.append(observation)
    missing = [item["unavailable_reason"] for item in evidence if item["passed"] is None]
    result = {"value": False if any(item["passed"] is False for item in evidence)
              else None if missing else True, "evidence": evidence}
    if missing:
        result["evidence_gaps"] = missing
        if result["value"] is None:
            result["unavailable_reason"] = "; ".join(missing)
    return result


def _measurement(receipt: object, inputs: dict[str, _Input], *, raw: bool) -> dict:
    receipt = _object(receipt, "measurement receipt")
    if "unavailable_reason" in receipt:
        return _unavailable(_text(receipt["unavailable_reason"], "unavailable_reason"))
    if raw and receipt.get("precision") not in (
            "unrounded", "scientific_quantization", "original_ladder_input", "enclosing_interval"):
        return _unavailable("Exact original ladder-input precision is not established")
    evidence = None
    if raw:
        evidence = receipt.get("precision_evidence")
        if not isinstance(evidence, dict) or not evidence.get("description"):
            return _unavailable("Unrounded precision provenance is missing")
        _input(evidence.get("input"), inputs)
        _text(evidence.get("description"), "precision_evidence.description")
    branch = None
    if "requires" in receipt:
        branch = _gate(receipt["requires"], inputs)
        if branch["value"] is not True:
            return _unavailable("Task-supported measurement branch is not established")
    try:
        selected, provenance = _select(receipt, inputs)
    except _UnavailableReceipt as exc:
        return _unavailable(str(exc))
    number = _finite(selected)
    if number is None:
        return _unavailable("Receipt does not contain a finite numeric measurement")
    result = {"value": number, "source": provenance}
    if raw:
        result.update(precision=receipt["precision"], precision_evidence=evidence)
        if receipt["precision"] == "enclosing_interval":
            result.update(value=None, displayed_value=number,
                          interval=_object(receipt.get("interval"), "measurement interval"))
            _bounds(result)
    if branch is not None:
        result["branch_evidence"] = branch
    return result


def _record_identity(record: dict) -> tuple[str, str]:
    return (_text(record.get("task"), "record.task"),
            _text(record.get("trial_id"), "record.trial_id"))


def _known_failure(valid: dict, eligible: dict, reference: dict, comparison: dict) -> bool:
    """An observed invalid candidate cannot clear an otherwise evaluable rung."""
    delta, threshold = _finite(comparison.get("delta")), _finite(comparison.get("threshold"))
    return (valid["value"] is False and eligible["value"] is True
            and _finite(reference.get("value")) is not None and delta is not None and delta > 0
            and threshold is not None)


def _decisions(task: str, candidate: dict, valid: dict, references: dict,
               eligibility: dict) -> dict:
    """Use the shared policy for exact values and every enclosing endpoint."""
    decision = clear_policy.evaluate_strict_clear(
        task, candidate["value"], {level: references[level]["value"] for level in LEVELS},
        valid=valid["value"] is True,
        eligible={level: eligibility[level]["value"] is True for level in LEVELS},
    )
    result = {"clear_snapshot": decision["clear_snapshot"], "unavailable_reasons": {},
              "decision_status": {}, "interval_comparisons": {}}
    for level in LEVELS:
        reference, eligible = references[level], eligibility[level]
        cbounds, rbounds = _bounds(candidate), _bounds(reference)
        comparison = decision["clear_snapshot"]["references"][level]
        reasons = []
        for label, observation in (("candidate", candidate), ("validity", valid),
                                    (f"{level} reference", reference), (f"{level} eligibility", eligible)):
            if observation["value"] is None and "interval" not in observation:
                reasons.append(f"{label}: {observation['unavailable_reason']}")
        if eligible["value"] is False:
            reasons.append(f"{level} reference is ineligible under original gates")
        corners = []
        interval = "interval" in candidate or "interval" in reference
        if interval and rbounds is not None:
            for c in sorted(set(cbounds)) if cbounds is not None else (None,):
                for r in sorted(set(rbounds)):
                    endpoint = clear_policy.evaluate_strict_clear(
                        task, c, {level: r}, valid=valid["value"] is True,
                        eligible={level: eligible["value"] is True},
                    )["clear_snapshot"]["references"][level]
                    corners.append({"candidate": c, **endpoint})
            result["interval_comparisons"][level] = corners
        known_failure = (_known_failure(valid, eligible, reference, comparison) if not interval else
                         bool(corners) and all(_known_failure(
                             valid, eligible, {"value": corner["reference"]}, corner) for corner in corners))
        flag, status = None, "unavailable"
        if known_failure:
            flag, status, reasons = False, "known_invalid_candidate", []
        elif not reasons:
            comparisons = corners if interval else [comparison]
            if comparisons and all(item["status"] == "clear" for item in comparisons):
                flag, status = True, "clear_by_interval" if interval else "clear"
            elif comparisons and all(item["status"] == "within_margin" for item in comparisons):
                flag, status = False, "within_margin_by_interval" if interval else "within_margin"
            else:
                reasons.append("Enclosing intervals cross or do not establish a strict threshold side"
                               if interval else comparison["status"])
        result[f"{level}_clear"] = flag
        result["unavailable_reasons"][level] = reasons
        result["decision_status"][level] = status
    return result


def policy_binding() -> dict[str, str]:
    """Return the installed policy version and exact policy/helper byte digests.

    Callers pin this binding in input manifests before exporting. Changing either
    file requires a new manifest, even when the policy's human name is unchanged.
    """
    return {"version": clear_policy.POLICY_VERSION,
            "sha256": clear_policy.POLICY_SHA256,
            "helper_source_sha256": _sha256(Path(clear_policy.__file__).read_bytes())}


def _binding(binding: object) -> dict:
    binding = _object(binding, "clear_policy")
    _text(binding.get("version"), "clear_policy.version")
    for field in ("sha256", "helper_source_sha256"):
        _digest(binding.get(field), f"clear_policy.{field}")
    return binding


def _admission(record: dict, inputs: dict[str, _Input]) -> dict:
    admission = _object(record.get("admission"), "record.admission")
    task, trial = _record_identity(record)
    sources = {}
    for field, expected, role in (("catalog_task", task, "catalog"),
                                  ("ledger_trial", trial, "ledger")):
        receipt = _object(admission.get(field), field)
        source = _input(receipt.get("input"), inputs)
        if source.role != role:
            raise ClearResultsError(f"{field} must select the accepted {role}")
        value, provenance = _select(receipt, inputs)
        if value != expected:
            raise ClearResultsError(f"Cohort identity mismatch for {task}: {field}")
        sources[field] = provenance
    accepted = _gate(admission.get("accepted"), inputs)
    if accepted["value"] is not True:
        raise ClearResultsError(f"Row is not established as accepted: {task}/{trial}")
    sources["accepted"] = accepted
    for field in ("result", "detail"):
        source = _input(record.get(field), inputs)
        receipt = _object(admission.get(f"{field}_sha256"), f"admission.{field}_sha256")
        digest, provenance = _select(receipt, inputs)
        if digest != source.sha256:
            raise ClearResultsError(f"Accepted {field} identity mismatch: {task}/{trial}")
        sources[f"{field}_sha256"] = provenance
    return sources


def _native_observations(record: dict, inputs: dict[str, _Input], binding: dict) -> tuple[dict, dict, dict]:
    """Bind a forward reporter receipt and its preserved scientific outputs."""
    native = _input(record.get("native_snapshot"), inputs)
    original = _object(_parse(native.raw), "native snapshot")
    unavailable = native.path.name == "clear_unavailable.json"
    if native.path.name not in ("clear_snapshot.json", "clear_unavailable.json"):
        raise ClearResultsError("Native rows require their original reporting sidecar")
    expected_schema = "climb.clear-native-unavailable/v1" if unavailable else "climb.clear-native/v1"
    if original.get("schema_version") != expected_schema:
        raise ClearResultsError("Unrecognized native reporting schema")
    if native.role != "native_snapshot" or native.path.parent != _input(record["detail"], inputs).path.parent:
        raise ClearResultsError("Native sidecar must belong to the accepted verifier output")
    if (original.get("helper_source_sha256") != binding["helper_source_sha256"]
            or original.get("clear_policy") != binding["version"]
            or original.get("clear_policy_sha256") != binding["sha256"]):
        raise ClearResultsError("Native snapshot policy/helper identity mismatch")
    adapter = _input(record.get("native_adapter"), inputs)
    if original.get("adapter_source_sha256") != adapter.sha256:
        raise ClearResultsError("Native adapter source identity mismatch")
    hashes = _object(original.get("scientific_output_sha256"), "scientific_output_sha256")
    audit = _object(record.get("scientific_output"), "record.scientific_output")
    if ("reward.json" not in hashes or set(audit) != set(hashes)
            or set(hashes) - {"reward.json", "reward_detail.json"}):
        raise ClearResultsError("Native scientific-output bindings are incomplete")
    for name, identity in audit.items():
        source = _input(identity, inputs)
        if (source.path != native.path.parent / "scientific_output" / name
                or source.sha256 != _digest(hashes[name], "scientific_output_sha256")):
            raise ClearResultsError(f"Native scientific-output identity mismatch: {name}")
    scientific_reward = _object(_parse(_input(audit["reward.json"], inputs).raw), "scientific reward")
    current_reward_input = _input(record["reward"].get("input"), inputs)
    mutable_flags = {f"{level}_clear" for level in LEVELS}
    if current_reward_input.sha256 != _input(audit["reward.json"], inputs).sha256:
        raise ClearResultsError("Native reward bytes differ from preserved scientific output")
    selected_reward = _measurement(record["reward"], inputs, raw=False)["value"]
    if _finite(scientific_reward.get("reward")) != selected_reward:
        raise ClearResultsError("Native canonical reward differs from preserved scientific scalar")
    scientific_detail = (_object(_parse(_input(audit["reward_detail.json"], inputs).raw), "scientific detail")
                         if "reward_detail.json" in audit else {})
    current_detail = _object(_parse(_input(record["detail"], inputs).raw), "native detail")
    for name, value in scientific_detail.items():
        if name not in mutable_flags and (name not in current_detail or current_detail[name] != value):
            raise ClearResultsError(f"Native detail changed scientific field: {name}")
    for name in ("horizon_index", "correctness"):
        original_scalar = scientific_reward.get(name, scientific_detail.get(name))
        if _finite(original_scalar) != _measurement(record[name], inputs, raw=False)["value"]:
            raise ClearResultsError(f"Native {name} differs from preserved scientific scalar")
    native_inputs = _object(original.get("native_inputs"), "native_inputs")
    if set(native_inputs) != {"candidate", "references", "valid", "eligible"}:
        raise ClearResultsError("Native reporter omitted original tri-state inputs")
    native_refs = _object(native_inputs["references"], "native_inputs.references")
    native_eligible = _object(native_inputs["eligible"], "native_inputs.eligible")
    if set(native_refs) != set(LEVELS) or set(native_eligible) != set(LEVELS):
        raise ClearResultsError("Native reporter must retain every original rung")
    states = [native_inputs["valid"], *native_eligible.values()]
    if any(type(value) is not bool and value is not None for value in states):
        raise ClearResultsError("Native original gate states must be boolean or unknown")
    if any(value is not None and _finite(value) is None
           for value in [native_inputs["candidate"], *native_refs.values()]):
        raise ClearResultsError("Native measurements must be finite numbers or unknown")
    if original.get("task") != record["task"]:
        raise ClearResultsError("Native task identity mismatch")
    science_exit = original.get("science_exit_code")
    if type(science_exit) is not int or original.get("execution_status") != (
            "execution_failure" if science_exit else "completed"):
        raise ClearResultsError("Native scientific execution status is incomplete or inconsistent")
    if science_exit and any(value is not None for value in [
            native_inputs["candidate"], native_inputs["valid"], *native_refs.values(), *native_eligible.values()]):
        raise ClearResultsError("Failed scientific execution retained stale evaluable inputs")
    _object(original.get("clear_snapshot"), "native clear_snapshot")
    precision = {"input": native.id, "adapter_input": adapter.id,
                 "description": "Exact original ladder input retained by the native reporter, "
                                "including any scientific quantization before the ladder"}

    def raw_receipt(pointer: str) -> dict:
        return {"input": native.id, "pointer": pointer, "precision": "original_ladder_input",
                "precision_evidence": precision}

    def gate(pointer: str) -> dict:
        return {"all_of": [{"input": native.id, "pointer": pointer, "equals": True}]}

    prefix = "/native_inputs"
    observations = {
        "candidate": raw_receipt(prefix + "/candidate"),
        "valid": gate(prefix + "/valid"),
        "references": {
            level: {"metric": raw_receipt(f"{prefix}/references/{level}"),
                    "eligible": gate(f"{prefix}/eligible/{level}")}
            for level in LEVELS
        },
    }
    if science_exit:
        observations["candidate"] = _unavailable(
            f"execution_failure: original scientific entry exited with status {science_exit}")
    provenance = {"snapshot": native.id, "adapter": adapter.id, "scientific_output": audit,
                  "science_exit_code": science_exit, "execution_status": original["execution_status"],
                  "source_observations": _object(original.get("observations", {}), "native observations"),
                  "input_diagnostics": _object(original.get("input_diagnostics", {}), "native input_diagnostics"),
                  "reporting_unavailable_reasons": original.get("unavailable_reasons", {})}
    return original, observations, provenance


def _derive_record(record: dict, inputs: dict[str, _Input], cohort: str,
                   binding: dict) -> dict:
    task, trial = _record_identity(record)
    admission = _admission(record, inputs)
    source_kind = record.get("source_kind")
    if source_kind not in ("historical_derivation", "native"):
        raise ClearResultsError("source_kind must be historical_derivation or native")
    scalars = {name: _measurement(record.get(name), inputs, raw=False)
               for name in ("reward", "horizon_index", "correctness")}
    if scalars["reward"]["value"] is None:
        raise ClearResultsError(f"Canonical scalar reward is unavailable: {task}/{trial}")
    reward_input = _input(record["reward"].get("input"), inputs)
    if reward_input.path.name != "reward.json" or record["reward"].get("pointer") != "/reward":
        raise ClearResultsError("Canonical reward must select reward.json /reward")
    if reward_input.path.parent.resolve() != _input(record["detail"], inputs).path.parent.resolve():
        raise ClearResultsError("Canonical reward must belong to the accepted detail's verifier")
    observations = record
    original = None
    native_binding = None
    if source_kind == "native":
        original, observations, native_binding = _native_observations(record, inputs, binding)
        if any(receipt.get("precision") == "enclosing_interval" for receipt in
               [record.get("candidate", {}), *[r.get("metric", {}) for r in
                                                record.get("references", {}).values()]]):
            raise ClearResultsError("Native reporting requires exact original ladder inputs")
    candidate = _measurement(observations.get("candidate"), inputs, raw=True)
    valid = _gate(observations.get("valid"), inputs)
    references = _object(observations.get("references"), "references")
    raw_refs, eligibility = {}, {}
    for level in LEVELS:
        reference = _object(references.get(level), f"references.{level}")
        raw_refs[level] = _measurement(reference.get("metric"), inputs, raw=True)
        eligibility[level] = _gate(reference.get("eligible"), inputs)
    decision = _decisions(task, candidate, valid, raw_refs, eligibility)
    task_definition = clear_policy.get_task_policy(task)
    limitations = record.get("limitations", [])
    if not isinstance(limitations, list) or any(not isinstance(item, str) for item in limitations):
        raise ClearResultsError("record.limitations must be an array of strings")
    scientific_sources = record.get("scientific_sources", [])
    if not isinstance(scientific_sources, list):
        raise ClearResultsError("record.scientific_sources must be an array of input IDs")
    for source in scientific_sources:
        _input(source, inputs)
    result = {
        "schema_version": RESULT_SCHEMA, "cohort_id": cohort,
        "task": task, "trial_id": trial, "source_kind": source_kind,
        "clear_policy": dict(binding), "task_definition": task_definition,
        "task_policy_sha256": _sha256(_canonical(task_definition)),
        "result": record["result"], "detail": record["detail"],
        "admission": admission,
        "scientific_sources": scientific_sources, "limitations": limitations,
        **{name: scalar["value"] for name, scalar in scalars.items()},
        "scalar_receipts": scalars,
        "observations": {"candidate": candidate, "valid": valid,
                         "references": raw_refs, "eligible": eligibility},
        **decision,
    }
    if source_kind == "native":
        if original["clear_snapshot"] != decision["clear_snapshot"]:
            raise ClearResultsError("Native snapshot disagrees with verified raw observations")
        reported_reasons = _object(original.get("unavailable_reasons", {}), "native unavailable_reasons")
        unknown = {level for level in LEVELS if result[f"{level}_clear"] is None}
        if (set(reported_reasons) != unknown or any(
                not isinstance(why, list) or not why or any(not isinstance(reason, str) or not reason for reason in why)
                for why in reported_reasons.values())):
            raise ClearResultsError("Native unavailable reasons disagree with nullable decisions")
        if bool(unknown) != (original["schema_version"] == "climb.clear-native-unavailable/v1"):
            raise ClearResultsError("Native envelope schema disagrees with its coverage")
        for level in LEVELS:
            key = f"{level}_clear"
            if key not in original or (original[key] is not None and (
                    type(original[key]) not in (bool, int) or original[key] not in (0, 1))):
                raise ClearResultsError(f"Invalid native {level} decision")
            if original[key] != result[key]:
                raise ClearResultsError(f"Native {level} decision disagrees with verified availability/gates")
        result["native_snapshot"] = native_binding["snapshot"]
        result["native_binding"] = native_binding
    result["record_sha256"] = _sha256(_canonical(result))
    return result


def validate_clear_records(records: list[dict], *, clear_version: str,
                           cohort_id: str | None = None) -> dict:
    """Validate one strict policy/cohort before aggregation; return its binding.

    Unknown flags are nullable and require reasons. Malformed records are errors,
    never a request to read legacy flags. This validates the exported snapshot and
    content hashes without reopening historical inputs or executing a task.
    """
    if not records:
        raise ClearResultsError("Strict aggregation requires a nonempty selected cohort")
    binding = _binding(_object(records[0], "record").get("clear_policy"))
    if binding["version"] != clear_version:
        raise ClearResultsError(f"Expected clear policy {clear_version!r}")
    cohort = _text(records[0].get("cohort_id"), "cohort_id")
    if cohort_id is not None and cohort != cohort_id:
        raise ClearResultsError(f"Expected cohort {cohort_id!r}, got {cohort!r}")
    identities = set()
    tasks = set()
    for record in records:
        record = _object(record, "record")
        if record.get("schema_version") != RESULT_SCHEMA:
            raise ClearResultsError("Unknown strict result schema")
        if record.get("cohort_id") != cohort or record.get("clear_policy") != binding:
            raise ClearResultsError("Mixed strict policy bindings or cohorts")
        identity = _record_identity(record)
        if identity in identities or identity[0] in tasks:
            raise ClearResultsError(f"Duplicate task/trial in selected cohort: {identity}")
        identities.add(identity)
        tasks.add(identity[0])
        content = {key: value for key, value in record.items() if key != "record_sha256"}
        if record.get("record_sha256") != _sha256(_canonical(content)):
            raise ClearResultsError(f"Strict record content hash mismatch: {identity}")
        if record.get("source_kind") not in ("historical_derivation", "native"):
            raise ClearResultsError("Unknown strict result source_kind")
        if _finite(record.get("reward")) is None:
            raise ClearResultsError("Strict record requires its original finite scalar reward")
        for name in ("horizon_index", "correctness"):
            if name not in record:
                raise ClearResultsError(f"Missing original {name} availability")
            if record.get(name) is not None and _finite(record[name]) is None:
                raise ClearResultsError(f"Invalid original {name}")
        definition = _object(record.get("task_definition"), "task_definition")
        if record.get("task_policy_sha256") != _sha256(_canonical(definition)):
            raise ClearResultsError("Task policy definition hash mismatch")
        reasons = _object(record.get("unavailable_reasons"), "unavailable_reasons")
        snapshot = _object(record.get("clear_snapshot"), "clear_snapshot")
        comparisons = _object(snapshot.get("references"), "snapshot.references")
        _object(record.get("decision_status"), "decision_status")
        if snapshot.get("task") != identity[0]:
            raise ClearResultsError("Snapshot task identity mismatch")
        if any(snapshot.get(key) != definition.get(key) for key in ("metric", "direction", "margin")):
            raise ClearResultsError("Snapshot differs from the bound task policy definition")
        observations = _object(record.get("observations"), "observations")
        validity = _object(observations.get("valid"), "observations.valid")
        if type(validity.get("value")) is not bool and validity.get("value") is not None:
            raise ClearResultsError("Original validity must be boolean or unknown")
        if snapshot.get("valid") is not (validity.get("value") is True):
            raise ClearResultsError("Snapshot validity disagrees with original evidence")
        candidate = _object(observations.get("candidate"), "observations.candidate")
        if snapshot.get("candidate") != candidate.get("value"):
            raise ClearResultsError("Snapshot candidate differs from its raw observation")
        scalars = _object(record.get("scalar_receipts"), "scalar_receipts")
        for name in ("reward", "horizon_index", "correctness"):
            if _object(scalars.get(name), f"scalar_receipts.{name}").get("value") != record[name]:
                raise ClearResultsError(f"Original {name} differs from its receipt")
        for level in LEVELS:
            if f"{level}_clear" not in record:
                raise ClearResultsError(f"Missing versioned {level}_clear")
            flag = record.get(f"{level}_clear")
            if type(flag) is not bool and flag is not None:
                raise ClearResultsError(f"{level}_clear must be boolean or null")
            why = reasons.get(level)
            if not isinstance(why, list) or any(not isinstance(s, str) or not s for s in why):
                raise ClearResultsError(f"Invalid {level} unavailable reasons")
            if (flag is None) != bool(why):
                raise ClearResultsError(f"{level} availability disagrees with reasons")
            comparison = _object(comparisons.get(level), f"snapshot.references.{level}")
            eligible = _object(_object(observations.get("eligible"), "observations.eligible").get(level), "eligibility")
            reference = _object(_object(observations.get("references"), "observations.references").get(level), "reference")
            if type(eligible.get("value")) is not bool and eligible.get("value") is not None:
                raise ClearResultsError("Original eligibility must be boolean or unknown")
            if (comparison.get("reference") != reference.get("value")
                    or comparison.get("eligible") is not (eligible.get("value") is True)):
                raise ClearResultsError("Snapshot reference differs from original reference evidence")
        expected = _decisions(identity[0], candidate, validity,
                              observations["references"], observations["eligible"])
        for field, value in expected.items():
            if record.get(field) != value:
                raise ClearResultsError(
                    "Strict decision differs from established raw inputs and original gates: " + field)
    return binding


def read_clear_results(path: str | Path, *, clear_version: str,
                       cohort_id: str | None = None) -> dict:
    """Read exactly one derived export, verifying its schema, cohort and hashes."""
    export = _object(_parse(Path(path).read_bytes()), "clear results")
    if export.get("schema_version") != RESULT_SCHEMA:
        raise ClearResultsError("Unknown clear results schema")
    content = {key: value for key, value in export.items() if key != "content_sha256"}
    if export.get("content_sha256") != _sha256(_canonical(content)):
        raise ClearResultsError("Clear results content hash mismatch")
    records = export.get("records")
    if not isinstance(records, list):
        raise ClearResultsError("records must be an array")
    binding = validate_clear_records(records, clear_version=clear_version, cohort_id=cohort_id)
    if export.get("coverage") != _coverage(records):
        raise ClearResultsError("Export coverage differs from its nullable decisions")
    if export.get("clear_policy") != binding or export.get("cohort_id") != records[0]["cohort_id"]:
        raise ClearResultsError("Envelope and record policy/cohort disagree")
    _digest(_object(export.get("manifest"), "manifest").get("sha256"), "manifest.sha256")
    entries = export.get("inputs")
    if not isinstance(entries, list) or not entries:
        raise ClearResultsError("Export requires input bindings")
    identities = set()
    for entry in entries:
        entry = _object(entry, "input binding")
        identity = _text(entry.get("id"), "input.id")
        if identity in identities:
            raise ClearResultsError("Duplicate export input identity")
        identities.add(identity)
        _digest(entry.get("sha256"), "input.sha256")
        _text(entry.get("path"), "input.path")
        _text(entry.get("role"), "input.role")
    return export


def _coverage(records: list[dict]) -> dict:
    return {level: {"total": len(records),
                    "available": sum(row[f"{level}_clear"] is not None for row in records),
                    "unknown": sum(row[f"{level}_clear"] is None for row in records),
                    "clear_count": sum(row[f"{level}_clear"] is True for row in records)}
            for level in LEVELS}


def export_clear_results(manifest_path: str | Path, output_path: str | Path, *,
                         expected_policy_version: str,
                         expected_policy_sha256: str,
                         input_root: str | Path | None = None) -> dict:
    """Exclusively create a derived export from a reviewed receipt manifest.

    ``manifest_path`` names a ``climb.clear-inputs/v1`` document, including the
    installed helper source hash. ``output_path`` must be a new file and may
    share an experiment directory with its immutable inputs. Expected version/hash are explicit CLI selection, not
    inferred from old flags. For a bounded remote replay, ``input_root`` contains
    an exact copy of listed absolute paths relative to ``/``; provenance retains
    original locators and every byte hash is still checked. Input/hash/schema errors raise rather than omitting
    rows; missing scientific evidence is an explicit unavailable observation.
    The returned document is the exact object written to the new file.
    """
    manifest_path, output_path = Path(manifest_path).resolve(), Path(output_path)
    if output_path.is_symlink():
        raise FileExistsError(f"Output is an existing symlink: {output_path}")
    output_path = output_path.resolve()
    raw_manifest = manifest_path.read_bytes()
    manifest = _object(_parse(raw_manifest), "manifest")
    if manifest.get("schema_version") != INPUT_SCHEMA:
        raise ClearResultsError("Unknown clear input schema")
    binding = _binding(manifest.get("clear_policy"))
    if (binding["version"] != expected_policy_version
            or binding["sha256"] != expected_policy_sha256 or binding != policy_binding()):
        raise ClearResultsError("Manifest does not match the explicitly selected installed policy/helper")
    registry = clear_policy.load_policy_registry()
    if any(policy.get("margin") is None for policy in registry["tasks"].values()):
        raise ClearResultsError("Shared policy still contains unavailable task margins")
    cohort = _text(manifest.get("cohort_id"), "cohort_id")
    inputs = _inputs(manifest, Path(input_root).resolve() if input_root is not None else None)
    # A new metrics subdirectory may share the experiment root with inputs.
    # Protect each actual input and the manifest; exclusive creation protects
    # all other existing files.
    if output_path == manifest_path:
        raise ClearResultsError("Output must not overwrite the input manifest")
    for source in inputs.values():
        for path in (source.path, source.read_path):
            if output_path == path.resolve():
                raise ClearResultsError(f"Output must not overwrite input: {path}")
    rows = manifest.get("records")
    if not isinstance(rows, list) or not rows:
        raise ClearResultsError("Manifest records must be a nonempty array")
    records = [_derive_record(_object(row, "record"), inputs, cohort, binding) for row in rows]
    validate_clear_records(records, clear_version=expected_policy_version, cohort_id=cohort)
    export = {"schema_version": RESULT_SCHEMA, "cohort_id": cohort,
              "clear_policy": binding,
              "manifest": {"path": str(manifest_path), "sha256": _sha256(raw_manifest)},
              "inputs": [source.binding() for source in inputs.values()], "records": records,
              "coverage": _coverage(records)}
    export["content_sha256"] = _sha256(_canonical(export))
    payload = json.dumps(export, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return export
