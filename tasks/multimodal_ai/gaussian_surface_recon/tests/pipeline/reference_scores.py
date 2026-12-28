"""Validate retained measurements and the separately sealed current installation."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def namespace_source(raw, transform):
    """Apply the exact separately archived namespace transformation."""
    allowed = {"_drain_loop_test", "loop_test_cli", "loop_test_server.py", "zz-task-venv.sh", "loop-test", "TASK_", "task_",
               "/opt/task_", "/run/task", "/var/lib/task", "/var/log/task",
               "_task/", "climb_bench", "climb"}
    if transform["kind"] != "namespace_only" or transform["new_scientific_measurements"] is not False:
        raise ValueError("historical namespace transformation differs")
    for original, current in transform["replacements"]:
        if not original or current not in allowed:
            raise ValueError("historical namespace transformation differs")
        raw = raw.replace(original.encode(), current.encode())
    return raw


def computational_ast(raw):
    """Compare executable Python after the declared namespace substitution."""
    tree = ast.parse(raw.decode())
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                node.body.pop(0)
    return ast.dump(tree, include_attributes=False)


def ladder_inputs_ast(raw):
    """Keep the complete metric, reference and validity checks before scoring."""
    tree = ast.parse(raw.decode())
    ladder, = (node for node in tree.body
               if isinstance(node, ast.FunctionDef) and node.name == "compute_ladder")
    end = max(i for i, node in enumerate(ladder.body) if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "correct" for t in node.targets))
    return ast.dump(ast.Module(body=ladder.body[:end + 1], type_ignores=[]))


def source_retention_ast(raw):
    """Remove the sealed final-source diagnostic addition from the measurement driver."""
    tree = ast.parse(raw.decode())
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.Import) and len(node.names) == 1
                         and node.names[0].name in {"hashlib", "json"})
                 and not (isinstance(node, ast.FunctionDef)
                          and node.name == "_retain_final_source")]
    addition = ast.dump(ast.parse(
        'if tag == "verify" and log_dir:\n    _retain_final_source(iso, log_dir)\n'
    ).body[0], include_attributes=False)
    removed = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            for statement in list(node.body):
                if ast.dump(statement, include_attributes=False) == addition:
                    node.body.remove(statement)
                    removed += 1
    if removed != 1:
        raise ValueError("final source retention invocation differs")
    return computational_ast(ast.unparse(tree).encode())


def loopback_fallback_ast(raw):
    """Compare candidate_exec.py outside the loopback netlink bring-up helpers."""
    tree = ast.parse(raw.decode())
    ignored_consts = {"_RTM_NEWLINK", "_NLM_F_REQUEST", "_NLM_F_ACK", "_NLMSG_ERROR"}
    ignored_funcs = {"_netlink_loopback_up", "_probe_loopback_tcp", "_loopback_up_or_die"}

    def _keep(node):
        if isinstance(node, ast.FunctionDef) and node.name in ignored_funcs:
            return False
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id in ignored_consts:
                return False
        return True

    tree.body = [node for node in tree.body if _keep(node)]
    return computational_ast(ast.unparse(tree).encode())


def feedback_measurement_calls(raw):
    """The feedback adapter must retain the exact single scientific invocation."""
    tree = ast.parse(raw.decode())
    calls = [ast.dump(node, include_attributes=False) for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and isinstance(node.func.value, ast.Name)
             and node.func.value.id == "score_driver" and node.func.attr == "measure"]
    if len(calls) != 1:
        raise ValueError("feedback measurement invocation differs")
    return calls


def _checked_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"source checksum differs: {path.name}")
    return raw


def verify_installation(tests_dir, infra_dir):
    """Check actual current hashes and the bounded historical namespace proof.

    Historical hashes never replace current hashes. Numerical pipeline files and
    the candidate executor must also have equal executable ASTs after the fixed
    namespace substitution. Metadata loading is a separately sealed adapter.
    """
    tests, infra = Path(tests_dir), Path(infra_dir)
    path = tests / "ladder/install_binding.json"
    binding = json.loads(path.read_text())
    if binding.get("schema_version") != 1 or binding.get("new_scientific_measurements") is not False:
        raise ValueError("current installation binding differs")
    historical = {}
    for name, row in binding["historical_records"].items():
        historical[name] = json.loads(_checked_bytes(tests / row["install_path"], row["sha256"]))
    for name, expected in binding["current_infra_files"].items():
        _checked_bytes(infra / name, expected)
    transform_row = binding["namespace_transform"]
    transform = json.loads(_checked_bytes(tests / transform_row["install_path"], transform_row["sha256"]))
    for relative, row in binding["files"].items():
        original = _checked_bytes(tests / row["historical_install_path"], row["historical_sha256"])
        if relative.startswith("tests/"):
            current_path = tests / relative.removeprefix("tests/")
        elif relative.startswith("infra/"):
            current_path = infra / relative.removeprefix("infra/")
        else:
            raise ValueError("current installation path is outside the grader")
        current = _checked_bytes(current_path, row["current_sha256"])
        comparison = row["comparison"]
        if comparison == "python_namespace":
            equal = computational_ast(namespace_source(original, transform)) == computational_ast(current)
        elif comparison == "namespace_text":
            equal = namespace_source(original, transform) == current
        elif comparison == "bytes":
            equal = original == current
        elif comparison == "metadata_adapter":
            # The reader itself is bound to actual bytes, independently of the
            # historical reader. Its scientific consumers are checked above.
            equal = relative == "tests/pipeline/reference_scores.py"
        elif comparison == "ladder_scoring":
            # Both versions are hash-bound. The mapping from metrics to points
            # changed, while the measured inputs and validity checks must agree.
            equal = (relative == "tests/pipeline/ladder_math.py"
                     and ladder_inputs_ast(namespace_source(original, transform))
                     == ladder_inputs_ast(current))
        elif comparison == "score_detail":
            call = b"ladder_math.score_detail(reward, clean)"
            equal = (relative == "tests/verify.py" and current.count(call) == 1
                     and computational_ast(namespace_source(original, transform))
                     == computational_ast(current.replace(call, b"clean")))
        elif comparison == "feedback_adapter":
            # This sealed successor changes error reporting, not scene selection,
            # execution, or scoring. Keep the exact shared measurement call.
            equal = (relative == "tests/loop_test_cli.py"
                     and feedback_measurement_calls(namespace_source(original, transform))
                     == feedback_measurement_calls(current))
        elif comparison == "source_retention":
            # Only the separately checksummed collection helper and its exact call
            # are added; every original scientific statement must still match.
            equal = (relative == "tests/pipeline/score_driver.py"
                     and computational_ast(namespace_source(original, transform))
                     == source_retention_ast(current))
        elif comparison == "loopback_fallback":
            # Only the netns lo rtnetlink bring-up fallback changed; every other
            # jail/mount/uid/seccomp/staging function must remain AST-identical.
            equal = (relative == "infra/candidate_exec.py"
                     and loopback_fallback_ast(namespace_source(original, transform))
                     == loopback_fallback_ast(current))
        else:
            raise ValueError("unknown current installation comparison")
        if not equal:
            raise ValueError(f"namespace proof differs: {relative}")
    return binding, historical, transform


def digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()


def read_scores(tests_dir, spec, infra_dir):
    """Return the complete ladder or raise on stale/inconsistent provenance.

    The offline signer checks receipts and executable reference source. The grader
    has neither reference source nor model weights, so it checks the signed record,
    calibration policy, installed evaluator and available candidate-executor code.
    These hashes detect drift; they are not cryptographic authorship signatures.
    """
    tests = Path(tests_dir)
    install = None
    if (tests / "ladder/install_binding.json").is_file():
        install, history, transform = verify_installation(tests, infra_dir)
        protocol, calibration = history["protocol"], history["calibration"]
    else:
        # Newly measured records can bind current source directly; no historical
        # hash aliases or namespace exemptions apply in that case.
        protocol = json.loads((tests / "ladder/protocol.json").read_text())
        calibration = json.loads((tests / "ladder/calibration.json").read_text())
    policy = calibration["policy"]
    binding = None
    if "runtime_binding_sha256" in policy:
        binding_path = (tests / install["historical_records"]["runtime_binding"]["install_path"]
                        if install else tests / "ladder/runtime_binding.json")
        binding_raw = binding_path.read_bytes()
        binding = json.loads(binding_raw)
        if (hashlib.sha256(binding_raw).hexdigest() != policy["runtime_binding_sha256"]
                or binding["current_protocol_sha256"] != digest(protocol)
                or binding["new_scientific_measurements"] is not False):
            raise ValueError("runtime maintenance binding differs")
        if os.environ.get("TASK_CPU_AFFINITY_LOCK") == "1":
            raise ValueError("calibrated GSR execution requires the default CPU affinity profile")
    semantics = protocol["semantics"]
    if install:
        # The archived note names the feedback command before its rename.
        # All numerical fields and the original signed protocol stay exact.
        scoring = semantics["scoring"]
        semantics = {**semantics, "scoring": {
            **scoring,
            "note": namespace_source(scoring["note"].encode(), transform).decode(),
        }}
    if semantics != {key: spec[key] for key in semantics}:
        raise ValueError("reference measurement semantics differ from spec")
    if policy["tie_tolerance"] != spec["tie_tolerance"]:
        raise ValueError("reference tolerance differs from calibration policy")
    if policy.get("baseline_tolerance", 0.0) != spec.get("baseline_tolerance", 0.0):
        raise ValueError("starter noise allowance differs from calibration policy")
    for name, expected in policy["grader_files"].items():
        row = (next(row for row in install["files"].values() if row["historical_sha256"] == expected)
               if install else None)
        target = (tests / row["historical_install_path"]
                  if install else tests / name.removeprefix("tests/"))
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"grading policy implementation changed: {name}")
    for name, expected in protocol["files"].items():
        if name.startswith("tests/"):
            row = (next(row for row in install["files"].values() if row["historical_sha256"] == expected)
                   if install else None)
            target = (tests / row["historical_install_path"]
                      if install else tests / name.removeprefix("tests/"))
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"reference evaluator changed: {name}")
    for name, expected in protocol["infra"].items():
        target = (tests / install["files"][f"infra/{name}"]["historical_install_path"]
                  if install else Path(infra_dir) / name)
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"candidate executor changed: {name}")
    scores = {}
    for name in ("baseline", "l1", "l2", "l3"):
        if name == "baseline":
            record = calibration["baseline"]
        else:
            sys.path.insert(0, str(infra_dir))
            from metadata import load_metadata
            meta = load_metadata(tests / f"ladder/{name}/meta.yaml")
            if meta["score"]["eligible"] is not True:
                raise ValueError(f"{name} reference is not eligible")
            record = {**meta["score"], **meta["attributes"]}
        fields = {key: record[key] for key in (
            "value", "source_sha256", "protocol_sha256", "measurement_sha256",
            "calibration_policy_sha256")}
        value = fields["value"]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 20:
            raise ValueError(f"invalid {name} CD")
        for key in fields.keys() - {"value"}:
            checksum = fields[key]
            if (not isinstance(checksum, str) or len(checksum) != 64
                    or any(c not in "0123456789abcdef" for c in checksum)):
                raise ValueError(f"invalid {name} {key}")
        if fields["protocol_sha256"] != digest(protocol):
            raise ValueError(f"{name} protocol checksum differs")
        if fields["calibration_policy_sha256"] != digest(policy):
            raise ValueError(f"{name} calibration policy differs")
        if record["signature_sha256"] != digest({"metric": spec["metric"], **fields}):
            raise ValueError(f"{name} reference checksum differs")
        if value != spec["test_oracle"]["rung_anchors"][name]:
            raise ValueError(f"{name} anchor differs from signed value")
        if binding is not None and any(record[key] != binding["retained_scores"][name][key]
                                       for key in ("value", "source_sha256", "measurement_sha256")):
            raise ValueError(f"{name} differs from the retained measurement binding")
        scores[name] = float(value)
    return scores
