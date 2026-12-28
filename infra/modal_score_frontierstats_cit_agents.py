#!/usr/bin/env python3
"""Score jailed external-agent CIT artifacts on one fixed private panel.

Jobs declare ``loop_test_calls`` and use the installed ``loop-test`` command.
Trajectory bytes are read directly so their evidence hashes remain reproducible.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, NamedTuple

import modal

IMAGE_REF = os.environ.get("TASK_CALIBRATION_IMAGE", "")
IMAGE_MATCH = re.fullmatch(r"ghcr\.io/[^@]+@sha256:([0-9a-f]{64})", IMAGE_REF)
if IMAGE_MATCH is None:
    raise RuntimeError("TASK_CALIBRATION_IMAGE must be immutable")
IMAGE_DIGEST = IMAGE_MATCH.group(1)

image = modal.Image.from_registry(
    IMAGE_REF,
    secret=modal.Secret.from_name(os.environ.get("TASK_GHCR_SECRET", "task-ghcr")),
).env({"TASK_CALIBRATION_IMAGE": IMAGE_REF})
app = modal.App("frontierstats-cit-agent-fixed-panel")

EXECUTION_PROTOCOL = "production_jailed_external_agent_vm_fixed_panel"
TASK_NAMES = {
    "model_x_conditional_randomization_test": "frontierstats-model-x-cit-reconstruction",
    "covariate_shift_conditional_independence_testing": "frontierstats-covariate-shift-cit-extension",
    # The catalog name changed; signed calibration records retain their protocol ID.
    "conditional_independence_testing": "frontierstats-shift-robust-cit",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(
        item
        for item in root.rglob("*")
        if item.is_file() and "__pycache__" not in item.parts and item.suffix != ".pyc"
    ):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _load_panel_module(task: Path):
    source = task / "tests" / "final_panel.py"
    spec = importlib.util.spec_from_file_location(f"agent_panel_{task.name}", source)
    if spec is None or spec.loader is None:
        raise OSError("cannot load CIT fixed-panel contract")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _ShellToken(NamedTuple):
    value: str
    raw: str
    kind: Literal["word", "operator"]
    expanded: bool = False


def _parameter_end(text: str, start: int) -> int:
    """Accept simple parameters; command substitution can execute hidden feedback."""
    if text.startswith(("$(", "$'", '$"'), start):
        raise ValueError("cannot count shell substitutions or generated commands")
    if text.startswith("${", start):
        end = text.find("}", start + 2)
        if end < 0 or re.fullmatch(
            r"(?:[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[?*@#$!\-])", text[start + 2:end]
        ) is None:
            raise ValueError("cannot count complex shell parameter expansion")
        return end + 1
    match = re.match(r"\$(?:[A-Za-z_][A-Za-z0-9_]*|[0-9]|[?*@#$!\-])", text[start:])
    return start + len(match[0]) if match else start + 1


def _shell_tokens(text: str) -> list[_ShellToken]:
    """Keep quoted words distinct from shell operators without executing a shell."""
    tokens: list[_ShellToken] = []
    raw: list[str] = []
    quote = ""
    expanded = False

    def word() -> None:
        nonlocal expanded
        if raw:
            source = "".join(raw)
            values = shlex.split(source, comments=False, posix=True)
            if len(values) != 1:
                raise ValueError("cannot count an ambiguous shell word")
            tokens.append(_ShellToken(values[0], source, "word", expanded))
            raw.clear()
            expanded = False

    cursor = 0
    while cursor < len(text):
        char = text[cursor]
        if char == "\0":
            raise ValueError("cannot count a shell command containing NUL")
        if quote == "'":
            raw.append(char)
            if char == quote:
                quote = ""
            cursor += 1
            continue
        if char == "\\":
            if cursor + 1 == len(text):
                raise ValueError("cannot count a trailing shell escape")
            following = text[cursor + 1]
            if following != "\n":
                raw.extend((char, following))
            cursor += 2
            continue
        if char == "`":
            raise ValueError("cannot count shell command substitution")
        if char == "$":
            end = _parameter_end(text, cursor)
            expanded |= end > cursor + 1
            raw.append(text[cursor:end])
            cursor = end
            continue
        if quote:
            raw.append(char)
            if char == quote:
                quote = ""
        elif char in {"'", '"'}:
            raw.append(char)
            quote = char
        elif char == "#" and not raw:
            end = text.find("\n", cursor)
            cursor = len(text) if end < 0 else end
            continue
        elif char.isspace():
            word()
            if char == "\n":
                tokens.append(_ShellToken(";", "\n", "operator"))
        elif char in "()":
            raise ValueError("cannot count shell groups, functions, or process substitution")
        elif char in ";&|<>":
            prefix = "".join(raw)
            if char in "<>" and prefix.isascii() and prefix.isdigit():
                raw.clear()
            else:
                word()
                prefix = ""
            match = re.match(r"[;&|<>]+", text[cursor:])
            assert match is not None
            operator = prefix + match[0]
            tokens.append(_ShellToken(operator, operator, "operator"))
            cursor += len(match[0])
            continue
        else:
            if char in "*?[{}":
                expanded = True
            raw.append(char)
        cursor += 1
    if quote:
        raise ValueError("cannot count an unterminated shell quote")
    word()
    return tokens


def _command_words(tokens: list[_ShellToken]) -> list[_ShellToken]:
    words = []
    cursor = 0
    while cursor < len(tokens):
        token = tokens[cursor]
        if token.kind == "operator":
            if re.fullmatch(r"(?:[0-9]*(?:<|>|>>|>\||<>|>&|<&)|&>>?)", token.value) is None:
                raise ValueError("cannot count unsupported shell redirection or control syntax")
            cursor += 1
            if cursor == len(tokens) or tokens[cursor].kind != "word":
                raise ValueError("cannot count a shell redirection without its target")
        else:
            words.append(token)
        cursor += 1
    return words


def _simple_submission_count(tokens: list[_ShellToken], command: str) -> int:
    words = _command_words(tokens)
    while words:
        while words and re.match(r"[A-Za-z_][A-Za-z0-9_]*=", words[0].raw):
            words.pop(0)
        if not words:
            return 0
        executable = words[0]
        if executable.expanded:
            raise ValueError("cannot count a dynamically selected shell command")
        name = Path(executable.value).name
        if executable.raw == executable.value and name in {
            "if", "then", "elif", "else", "fi", "for", "while", "until", "do", "done",
            "case", "esac", "select", "function", "{", "}", "!", "[[", "]]",
        }:
            raise ValueError("cannot count shell compound control syntax")
        if executable.value == "." or name in {
            "bash", "sh", "dash", "zsh", "ksh", "fish", "eval", "source",
            "exec", "alias", "unalias", "trap", "set", "shopt", "exit", "return",
            "break", "continue",
        }:
            raise ValueError("cannot count child shells or shell execution-state changes")
        if name in {"command", "builtin", "sudo", "time", "nohup"}:
            words.pop(0)
            if name == "command" and words and words[0].value in {"-v", "-V"}:
                return 0
            while words and words[0].value.startswith("-"):
                option = words.pop(0).value
                if option == "--":
                    break
                if option not in {"-p"} or name not in {"command", "time"}:
                    raise ValueError("cannot count unsupported shell wrapper options")
            if not words:
                raise ValueError("cannot count a shell wrapper without its command")
            continue
        if name == "env":
            words.pop(0)
            if words and words[0].value == "--":
                words.pop(0)
            if words and words[0].value.startswith("-"):
                raise ValueError("cannot count unsupported env options")
            continue
        if name == "timeout":
            words.pop(0)
            if not words or words[0].expanded or re.fullmatch(
                r"[0-9]+(?:\.[0-9]+)?[smhd]?", words.pop(0).value
            ) is None:
                raise ValueError("cannot count an unsupported timeout duration or option")
            if not words:
                raise ValueError("cannot count timeout without its command")
            continue
        if name != command:
            dispatches_code = name in {"node", "nodejs", "ruby", "perl", "xargs", "find"} or re.fullmatch(
                r"python(?:[0-9]+(?:\.[0-9]+)*)?", name
            ) is not None
            if dispatches_code and any(
                command in word.value for word in words[1:]
            ):
                raise ValueError("cannot count feedback hidden in executable code or dispatch")
            return 0
        arguments = words[1:]
        if any(argument.expanded for argument in arguments):
            raise ValueError("cannot count dynamically selected feedback arguments")
        values = [argument.value for argument in arguments]
        if any(value in {"-h", "--help"} for value in values):
            return 0
        return int(values in ([], ["submit"]))
    return 0


def _submission_count(shell_text: str, command: str) -> int:
    """Count direct dispatches; reject syntax whose execution count is ambiguous."""
    count = 0
    tokens: list[_ShellToken] = []
    conditional = False
    needs_command = False
    for token in _shell_tokens(shell_text):
        if token.kind == "operator" and token.value in {";", "|", "&&", "||", "&"}:
            if token.value in {"&&", "||", "&"}:
                conditional = True
            if tokens:
                count += _simple_submission_count(tokens, command)
                tokens = []
                needs_command = token.value in {"|", "&&", "||"}
            elif token.raw == "\n" and needs_command:
                continue
            elif token.value != ";" or needs_command:
                raise ValueError("cannot count a shell operator without its command")
        else:
            tokens.append(token)
    if tokens:
        count += _simple_submission_count(tokens, command)
    elif needs_command:
        raise ValueError("cannot count a trailing shell operator without its command")
    if count and conditional:
        raise ValueError("cannot establish feedback calls in conditional or background execution")
    return count


def _tool_shell_input(call: dict, command: str) -> list[str]:
    name = call.get("name", call.get("function_name", ""))
    name = name.rsplit(".", 1)[-1] if isinstance(name, str) else ""
    tool_input = call.get("input", call.get("arguments", {}))
    if name == "exec":
        raise ValueError("cannot count feedback inside JavaScript tool orchestration")
    if name in {"apply_patch", "read_file", "view_image"}:
        return []
    if isinstance(tool_input, str):
        try:
            decoded = json.loads(tool_input)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            tool_input = decoded
    shell_names = {"exec_command", "run_command", "shell_command", "bash_command"}
    if name not in shell_names | {"write_stdin"}:
        raise ValueError("cannot count feedback in an unsupported tool call")
    if isinstance(tool_input, str):
        if name == "write_stdin" or call.get("type") == "function_call":
            raise ValueError("shell function arguments must be a JSON object")
        return [tool_input]
    if not isinstance(tool_input, dict):
        raise ValueError("shell tool input must be a command or a JSON object")
    if name == "write_stdin":
        if tool_input.get("chars", "") != "":
            raise ValueError("cannot count commands split across interactive shell input")
        return []
    fields = [key for key in ("cmd", "command", "keystrokes") if key in tool_input]
    if len(fields) != 1 or not isinstance(tool_input[fields[0]], str):
        raise ValueError("shell tool input must declare one unambiguous command string")
    return [tool_input[fields[0]]]


def _step_keystrokes(step: dict, command: str) -> list[str]:
    tool_calls = step.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        values = []
        for call in tool_calls:
            if not isinstance(call, dict):
                raise ValueError("trajectory tool calls must be objects")
            values.extend(_tool_shell_input(call, command))
        return values
    message = step.get("message")
    if not isinstance(message, str):
        return []
    try:
        response = json.loads(message)
    except json.JSONDecodeError:
        return []
    commands = response.get("commands") if isinstance(response, dict) else None
    if commands is None:
        return []
    if not isinstance(commands, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("keystrokes"), str)
        for item in commands
    ):
        raise ValueError("terminal response commands must contain keystroke strings")
    return [item["keystrokes"] for item in commands]


def _trajectory_calls(session_log: Path, command: str) -> int:
    text = session_log.read_text(encoding="utf-8")
    try:
        trajectory = json.loads(text)
    except json.JSONDecodeError:
        trajectory = None
    if isinstance(trajectory, dict) and isinstance(trajectory.get("steps"), list):
        calls = 0
        for step in trajectory["steps"]:
            if not isinstance(step, dict) or step.get("source") not in {
                "assistant",
                "agent",
            }:
                continue
            calls += sum(_submission_count(value, command) for value in _step_keystrokes(step, command))
        return calls
    calls = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if not isinstance(event, dict):
            raise ValueError("trajectory events must be objects")
        payload = event.get("payload", {})
        if (
            event.get("type") != "response_item"
            or not isinstance(payload, dict)
            or payload.get("type") not in {"custom_tool_call", "function_call"}
        ):
            continue
        for tool_input in _tool_shell_input(payload, command):
            calls += _submission_count(tool_input, command)
    return calls


def _call_count_field(job: dict) -> str:
    """Require the current feedback count and validate its budget."""
    fields = {name for name in job if name.endswith("_calls")}
    if fields != {"loop_test_calls"}:
        raise ValueError("declare only the loop_test_calls feedback count")
    value = job["loop_test_calls"]
    if type(value) is not int or not 0 <= value <= 10:
        raise ValueError("each job must declare zero to ten feedback calls")
    return "loop_test_calls"


def _declared_trajectory_calls(session_log: Path, job: dict) -> tuple[str, int]:
    """Verify the declared count against the unchanged trajectory bytes."""
    field = _call_count_field(job)
    calls = _trajectory_calls(session_log, "loop-test")
    if calls != job[field]:
        raise RuntimeError("declared feedback count does not match raw agent trajectory")
    return field, calls


def _editable_files(task: Path, job: dict) -> dict[str, bytes]:
    candidate_path = Path(job["candidate"]).expanduser().resolve()
    config_path = Path(job["config"]).expanduser().resolve()
    artifact_dir = (
        Path(job.get("artifact_dir", candidate_path.parent)).expanduser().resolve()
    )
    fixed = set(
        tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))["files"][
            "fixed"
        ]
    )
    files = {
        "candidate.py": candidate_path.read_bytes(),
        "config.yaml": config_path.read_bytes(),
    }
    for path in sorted(artifact_dir.iterdir()):
        if (
            path.is_file()
            and path.suffix == ".py"
            and path.name not in fixed
            and path.name != "candidate.py"
        ):
            files[path.name] = path.read_bytes()
    return files


def _editable_sha256(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name, content in sorted(files.items()):
        encoded = name.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


RUN_FIXED_PANEL = r"""
import json
import os
import pathlib
import subprocess
import sys

root = pathlib.Path("/opt/task_grader")
sys.path.insert(0, str(root))
import final_panel

panel = final_panel.load_release_panel(
    root / "private" / final_panel.PANEL_FILENAME
)
command = [
    "/opt/frontierstats-venv/bin/python",
    "-I",
    str(root / "calibrate_ladder.py"),
    "--timeout",
    "14400",
    "--methods",
    "L3",
    "--image-digest-sha256",
    os.environ["TASK_CALIBRATION_IMAGE"].rsplit("@sha256:", 1)[1],
    "--private-panel-file",
    str(root / "private" / final_panel.PANEL_FILENAME),
]
process = subprocess.run(
    command,
    cwd=root,
    env={
        **os.environ,
        "TASK_CALIBRATION_TESTS_DIR": str(root),
    },
    capture_output=True,
    text=True,
    timeout=14700,
)
if process.returncode != 0:
    raise RuntimeError(process.stderr[-2000:] or process.stdout[-2000:])
report = json.loads(process.stdout)
rows = report.pop("rows", None)
if not isinstance(rows, list) or len(rows) != 1:
    raise RuntimeError("expected one fixed-panel row")
row = rows[0]
print(json.dumps({
    "metadata": report,
    "panel_fingerprint_sha256": panel.fingerprint_sha256,
    "panel_version": panel.version,
    "row": row,
}, sort_keys=True))
"""


def _score(task: Path, panel, job: dict) -> dict:
    files = _editable_files(task, job)
    evidence_path = Path(job["job_evidence"]).expanduser().resolve()
    session_path = Path(job["session_log"]).expanduser().resolve()
    evidence = evidence_path.read_bytes()
    session = session_path.read_bytes()
    count_field, call_count = _declared_trajectory_calls(session_path, job)
    sandbox = modal.Sandbox.create(
        "sleep",
        "15300",
        app=app,
        image=image,
        cpu=4,
        memory=16384,
        timeout=15300,
        block_network=True,
        experimental_options={"vm_runtime": True},
    )
    try:
        sandbox.filesystem.write_bytes(
            files["candidate.py"], "/opt/task_grader/_solution/L3/candidate.py"
        )
        sandbox.filesystem.write_bytes(
            files["config.yaml"], "/opt/task_grader/_handout/config.yaml"
        )
        for name, value in files.items():
            if name not in {"candidate.py", "config.yaml"}:
                sandbox.filesystem.write_bytes(value, f"/opt/task_grader/_handout/{name}")
        process = sandbox.exec(
            "/opt/frontierstats-venv/bin/python",
            "-I",
            "-c",
            RUN_FIXED_PANEL,
            workdir="/opt/task_grader",
            timeout=15000,
        )
        stdout = process.stdout.read()
        stderr = process.stderr.read()
        returncode = process.wait()
    finally:
        sandbox.terminate(wait=True)
    if returncode != 0:
        raise RuntimeError(
            f"{job['model']} scoring failed with exit code {returncode}: "
            + (stderr[-2000:].strip() or stdout[-2000:].strip())
        )
    raw = json.loads(stdout)
    if (
        raw.get("panel_version") != panel.PANEL_VERSION
        or raw.get("panel_fingerprint_sha256")
        != panel.EXPECTED_PANEL_FINGERPRINT_SHA256
    ):
        raise RuntimeError("agent score used the wrong CIT fixed panel")
    result = raw.get("row", {}).get("L3", {})
    metadata = raw.get("metadata", {})
    candidate_sha256 = hashlib.sha256(files["candidate.py"]).hexdigest()
    if metadata.get("l3_source_sha256") != candidate_sha256:
        raise RuntimeError("scored source hash does not match injected candidate")
    return {
        "model": job["model"],
        "trial_id": job["trial_id"],
        "status": "completed",
        "job_evidence_sha256": hashlib.sha256(
            b"job_result.json\0" + evidence + b"agent_trajectory\0" + session
        ).hexdigest(),
        "job_result_sha256": hashlib.sha256(evidence).hexdigest(),
        "codex_session_sha256": hashlib.sha256(session).hexdigest(),
        "agent_trajectory_sha256": hashlib.sha256(session).hexdigest(),
        "candidate_source_sha256": candidate_sha256,
        "editable_artifact_sha256": _editable_sha256(files),
        count_field: call_count,
        "correctness": int(float(result.get("correctness", 0.0)) == 1.0),
        "strict_validity": int(float(result.get("strict_validity", 0.0)) == 1.0),
        "validity_pass": int(float(result.get("validity", 0.0)) == 1.0),
        "agent_metric": float(result.get("metric", float("nan"))),
        "fixed_panel_fingerprint_sha256": raw["panel_fingerprint_sha256"],
        "score": result,
        "calibration_metadata": metadata,
    }


def _formal_l3(formal: dict, panel) -> float:
    rows = formal.get("rows")
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("formal report must contain one fixed-panel row")
    row = rows[0]
    if (
        row.get("panel_fingerprint_sha256") != panel.EXPECTED_PANEL_FINGERPRINT_SHA256
        or formal.get("image_digest_sha256") != IMAGE_DIGEST
    ):
        raise ValueError("formal report is bound to the wrong panel or image")
    result = row.get("L3", {})
    metric = float(result.get("metric", float("nan")))
    if (
        result.get("run_ok") != 1
        or result.get("validity") != 1.0
        or not math.isfinite(metric)
    ):
        raise ValueError("formal L3 is not a valid ceiling")
    return metric


@app.local_entrypoint()
def main(task_dir: str, jobs_file: str, formal_report: str, output: str) -> None:
    task = Path(task_dir).expanduser().resolve()
    if task.name not in TASK_NAMES:
        raise ValueError("unsupported CIT task")
    tests = task / "tests"
    panel = _load_panel_module(task)
    jobs = json.loads(Path(jobs_file).expanduser().resolve().read_text())
    if not isinstance(jobs, list) or len(jobs) < 3:
        raise ValueError("jobs file must contain at least three agent jobs")
    models = [job.get("model") for job in jobs]
    trials = [job.get("trial_id") for job in jobs]
    if len(set(models)) < 3 or len(set(trials)) < 3:
        raise ValueError("jobs must use three distinct models and trials")
    for job in jobs:
        _call_count_field(job)
    formal_path = Path(formal_report).expanduser().resolve()
    formal = json.loads(formal_path.read_text(encoding="utf-8"))
    l3_metric = _formal_l3(formal, panel)
    with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
        runs = list(executor.map(lambda job: _score(task, panel, job), jobs))
    tie = float(
        json.loads((tests / "ladder" / "spec.json").read_text(encoding="utf-8"))[
            "tie_tolerance"
        ]
    )
    passed = all(
        run["correctness"] == 1
        and run["strict_validity"] == 1
        and math.isfinite(run["agent_metric"])
        and (
            task.name == "model_x_conditional_randomization_test"
            or run["agent_metric"] < l3_metric - tie
        )
        and run["fixed_panel_fingerprint_sha256"]
        == panel.EXPECTED_PANEL_FINGERPRINT_SHA256
        for run in runs
    )
    report = {
        "schema_version": 1,
        "task": TASK_NAMES[task.name],
        "decision": "passed" if passed else "failed",
        "execution_protocol": EXECUTION_PROTOCOL,
        "image_digest_sha256": IMAGE_DIGEST,
        "formal_report_sha256": _sha256(formal_path),
        "panel_fingerprint_sha256": panel.EXPECTED_PANEL_FINGERPRINT_SHA256,
        "generator_revision_sha256": _sha256(tests / "hidden_generator.py"),
        "validity_reference_sha256": _sha256(tests / "validity_reference.json"),
        "handout_tree_sha256": _tree_sha256(tests / "_handout"),
        "scoring_tree_sha256": _tree_sha256(tests / "pipeline"),
        "agent_scorer_sha256": _sha256(Path(__file__).resolve()),
        "task_toml_sha256": _sha256(task / "task.toml"),
        "l3_metric": l3_metric,
        "tie_tolerance": tie,
        "runs": runs,
    }
    destination = Path(output).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(runs)} agent scores; decision={report['decision']}")
