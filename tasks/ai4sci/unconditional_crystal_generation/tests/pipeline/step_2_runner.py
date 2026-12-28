"""Isolated source runner for the CrystalGen-SUN train-reproduce protocol.

Final verification never trusts a submitted checkpoint.  It invokes the fixed
``interface.py`` twice from a clean, source-only staging directory:

* ``train`` writes a fresh terminal model under a verifier-created directory;
* ``generate`` loads only that model and writes the requested direct samples.

Both calls delegate to the shared The Climb Bench candidate executor.  Candidate
source, the frozen environment and the verifier-owned ``/models`` workspace are
read-only; only the requested output directory is writable, and the worker has
no network route.  This task module owns only the scientific command line,
environment allowlist, deadlines and output validation.
This module obtains raw outputs only; scientific scoring remains in step 3.
"""
from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from functools import cache

import yaml

_VENV_DEFAULT = "/opt/crystalgen-sun-venv"
_FIT_BUDGET_SEC = 7_200
_MAX_STRUCTURES_JSON_BYTES = 256 * 1024 * 1024
_STDERR_TAIL_BYTES = 64 * 1024
# How many trailing stderr lines a failing phase reports. One is not enough: the
# line that explains a failure is usually not the line that announces it.
_STDERR_REPORT_LINES = 6
_CANDIDATE_MODELS_ROOT = "/models"
# Where candidate_exec binds the phase's output directory inside the jail. It is
# the only writable path the child has; /models is bound read-only.
_SANDBOX_OUTPUT = "/output"
_CANDIDATE_EXEC = os.path.join(
    os.environ.get("TASK_INFRA_DIR", "/opt/task_infra"), "candidate_exec.py"
)

_STRIP_VARS = (
    "TASK_REFERENCE_POOL",
    "TASK_COVERAGE_POOL",
    "TASK_INPUTS_DIR",
    "TASK_HIDDEN_REGISTRY",
    "HIDDEN_DIR",
    "HIDDEN_SEED",
    "TASK_RELAXER_PATH",
    "TASK_FRAMEWORK_ROOT",
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "TESTS_DIR",
    "LOG_DIR",
    "HANDOUT_DIR",
    "FIXED_FILES_JSON",
    "TASK_INTERNAL_HANDOUT_DIR",
    "TASK_INTERNAL_FIXED_FILES_JSON",
    "TASK_ORACLE_CMD",
    "TASK_SERVER",
    "TASK_SOCK",
    "TASK_APP_DIR",
)

# CUDA, CPU thread limits, locale, and public-network proxy variables are
# runtime inputs rather than task secrets. Everything else is rebuilt below.
_SAFE_INHERITED_ENV = (
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES",
    "CUDA_DEVICE_ORDER",
    # The image budgets 16 host threads per DDP rank, with single-threaded
    # OpenBLAS. Dropping these makes every rank size its pools from the whole
    # host, oversubscribing the four-rank training CPU allowance.
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "LANG",
    "LC_ALL",
    "TZ",
)

@cache
def _candidate_exec():
    spec = importlib.util.spec_from_file_location(
        "task_crystalgen_candidate_exec", _CANDIDATE_EXEC
    )
    if spec is None or spec.loader is None:
        raise OSError(f"candidate executor unavailable at {_CANDIDATE_EXEC}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidate_scratch_parent() -> "str | None":
    """Return the verifier-owned tree exposed read-only to scored workers.

    Production images always provide ``/models``.  The debug-only fallback lets
    repository unit tests run without mutating the host root filesystem.
    """

    if os.path.isdir(_CANDIDATE_MODELS_ROOT):
        return _CANDIDATE_MODELS_ROOT
    if os.environ.get("TASK_DEBUG_ALLOW_SUBSET") == "1":
        return None
    raise RuntimeError(
        f"candidate workspace missing at {_CANDIDATE_MODELS_ROOT}"
    )


def _venv_python() -> str:
    venv = os.environ.get("TASK_PREBUILT_VENV", _VENV_DEFAULT)
    for name in ("python", "python3"):
        candidate = os.path.join(venv, "bin", name)
        if os.path.isfile(candidate) or os.path.islink(candidate):
            return candidate
    if os.environ.get("TASK_DEBUG_ALLOW_SUBSET") == "1":
        return sys.executable
    return ""


def _child_env(extra: "dict[str, str] | None" = None) -> dict[str, str]:
    env = {
        key: os.environ[key]
        for key in _SAFE_INHERITED_ENV
        if os.environ.get(key)
    }
    venv = os.environ.get("TASK_PREBUILT_VENV", _VENV_DEFAULT)
    env.update(
        {
            "PATH": (
                f"{venv}/bin:/usr/local/sbin:/usr/local/bin:"
                "/usr/sbin:/usr/bin:/sbin:/bin"
            ),
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_JIT": "0",
            "TMPDIR": "/tmp",
            "WANDB_MODE": "disabled",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    cuda_libs = [
        path
        for path in (
            "/usr/local/nvidia/lib",
            "/usr/local/nvidia/lib64",
            "/usr/local/cuda/lib64",
        )
        if os.path.isdir(path)
    ]
    if cuda_libs:
        env["LD_LIBRARY_PATH"] = ":".join(cuda_libs)
    if extra:
        env.update({str(key): str(value) for key, value in extra.items()})
    for variable in _STRIP_VARS:
        env.pop(variable, None)
    return env


def _regular_bounded_file(path: str, maximum_bytes: int) -> str:
    try:
        info = os.lstat(path)
    except OSError as exc:
        return f"output missing/unreadable: {exc}"
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return "output must be a single-link regular file"
    if info.st_size > maximum_bytes:
        return f"output is too large ({info.st_size} > {maximum_bytes} bytes)"
    return ""


def _seal_regular_tree(path: str) -> str:
    """Validate and make a candidate-produced model tree read-only."""

    try:
        root_info = os.lstat(path)
    except OSError as exc:
        return f"model directory missing/unreadable: {exc}"
    if not stat.S_ISDIR(root_info.st_mode) or stat.S_ISLNK(root_info.st_mode):
        return "model output must be a real directory"
    directories = []
    for current, names, files in os.walk(path, topdown=True, followlinks=False):
        directories.append(current)
        kept = []
        for name in names:
            child = os.path.join(current, name)
            try:
                info = os.lstat(child)
            except OSError as exc:
                return f"model directory unreadable: {exc}"
            if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
                return "model output contains a non-directory or linked directory"
            kept.append(name)
        names[:] = kept
        for name in files:
            child = os.path.join(current, name)
            try:
                info = os.lstat(child)
            except OSError as exc:
                return f"model file unreadable: {exc}"
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                return "model output contains a non-regular or linked file"
            os.chmod(child, 0o444)
    for directory in reversed(directories):
        os.chmod(directory, 0o555)
    return ""


def _run_interface(
    app_dir: str,
    argv: list[str],
    env: dict[str, str],
    timeout_sec: float,
    *,
    output_dir: str,
) -> dict:
    """Execute the fixed interface through the shared candidate executor."""

    result = {
        "ok": False,
        "error": "",
        "timed_out": False,
        "wall_s": 0.0,
        "stderr_tail": "",
        "formal_sandbox": True,
        "execution_boundary": "shared_candidate_exec",
    }
    interface_path = os.path.join(app_dir, "interface.py")
    if not os.path.isfile(interface_path):
        result["error"] = f"interface.py missing at {interface_path}"
        return result
    python = _venv_python()
    if not python:
        result["error"] = (
            "frozen verifier interpreter missing under "
            f"{os.environ.get('TASK_PREBUILT_VENV', _VENV_DEFAULT)}"
        )
        return result
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, mode=0o700, exist_ok=True)
    started = time.perf_counter()
    try:
        process = _candidate_exec().run(
            [python, "-I", interface_path, *argv],
            artifact_dir=app_dir,
            output_dir=output_dir,
            venv_dir=os.path.dirname(os.path.dirname(python)),
            env=env,
            timeout=timeout_sec,
            ro_binds=("/opt/task_contracts",),
            # cancel/drain SIGKILL the supervisor parent; its worker has
            # already left that process group. Carry its lifetime into the jail.
            bind_owner_lifetime=True,
        )
    except subprocess.TimeoutExpired:
        result["timed_out"] = True
        result["error"] = f"wall-clock timeout at {timeout_sec:.0f}s"
        return result
    except (OSError, PermissionError) as exc:
        result["error"] = f"spawn failed: {exc!r}"
        return result
    finally:
        result["wall_s"] = time.perf_counter() - started
    result["stderr_tail"] = (process.stderr or b"")[-_STDERR_TAIL_BYTES:].decode(
        "utf-8", "replace"
    )[-2000:]
    if process.returncode != 0:
        # Keep several trailing lines, not just the last one. A child that fails
        # on a missing/unreadable input prints the diagnosis first and the
        # verdict last; reporting only the verdict hid the actual cause behind a
        # misleading message and cost a full debugging cycle to recover.
        lines = [
            line for line in result["stderr_tail"].strip().splitlines() if line.strip()
        ]
        detail = " | ".join(lines[-_STDERR_REPORT_LINES:]) or f"exit {process.returncode}"
        result["error"] = f"exit {process.returncode}: {detail}"
        _open_phase_output(output_dir)
        return result
    result["ok"] = True
    _open_phase_output(output_dir)
    return result


def _open_phase_output(output_dir: str) -> None:
    """Make a finished phase's output readable to the next phase.

    The child writes through /output under test.sh's inherited `umask 077`, so
    everything it produces lands 0600/0700 and candidate_exec preserves those
    modes when it copies the tree back. The next phase reads this directory at
    its real path as an unprivileged account, so the prepared cache and the
    trained checkpoint would be unreadable to the very step that consumes them.
    Ownership is untouched -- root still owns it and the next phase gets it
    bound read-only, so this grants reading, never writing.
    """
    try:
        for root, dirs, files in os.walk(output_dir):
            for name in dirs:
                path = os.path.join(root, name)
                if not os.path.islink(path):
                    os.chmod(path, 0o755)
            for name in files:
                path = os.path.join(root, name)
                if not os.path.islink(path):
                    os.chmod(path, os.stat(path).st_mode & 0o7777 | 0o444)
    except OSError:
        # Best effort: a phase that produced nothing readable fails later with a
        # real diagnosis rather than here with a chmod traceback.
        pass


def _make_phase_dir(path: str) -> None:
    """Create a phase directory a later phase can still read.

    One phase's output is the next phase's input, and the next phase reads it at
    its real path through the jail's read-only /models bind while running as an
    unprivileged account. Under test.sh's `umask 077` -- which also masks the
    mode argument to makedirs -- these came out 0700 root, so training could not
    traverse the prepared work directory and failed on a path it was only ever
    going to read. Ownership stays root: the later phase gets it read-only, so
    the candidate can read its own earlier output but never modify it.
    """
    os.makedirs(path, exist_ok=True)
    os.chmod(path, 0o755)


def _sandbox_path(value, output_dir: str):
    """Rewrite a grader path into the view the sandboxed child actually has.

    ``candidate_exec`` bind-mounts the phase's output directory at ``/output``
    -- the only writable path in the jail -- and rewrites argv and env the same
    way. It cannot rewrite the *contents* of the config file, so any run: value
    naming the output directory has to be mapped here. Everything else (the
    corpus, an earlier phase's work directory) stays as-is: those live under
    the read-only /models bind and are reachable at their own path.
    """
    if not isinstance(value, str) or not output_dir:
        return value
    if value == output_dir:
        return _SANDBOX_OUTPUT
    if value.startswith(output_dir + os.sep):
        return _SANDBOX_OUTPUT + "/" + value[len(output_dir) + 1:]
    return value


def _compose_run_config(
    app_dir: str, command: str, run_values: dict, output_dir: str = ""
) -> str:
    """Merge the submitted config.yaml with the grader-owned run: block.

    The fixed command line is ``interface.py <cmd> --config <file>`` and the
    config file is the single channel: method parameters stay the agent's,
    while the reserved ``run:`` mapping (seeds, directories, cardinality) is
    always overwritten with grader-chosen values here, so a submitted run:
    block can never steer scoring inputs. The merged copy is written next to
    the staged source so the sandboxed worker can read it.
    """
    submitted = {}
    source = os.path.join(app_dir, "config.yaml")
    try:
        with open(source, encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if isinstance(loaded, dict):
            submitted = loaded
    except (OSError, yaml.YAMLError):
        submitted = {}
    submitted["run"] = {
        key: _sandbox_path(value, output_dir) for key, value in run_values.items()
    }
    # Generation seeds can run concurrently against the same read-only source.
    # Never overwrite another child's config while it is loading its seed,
    # model or output path. Prepare/train remain single, separate phases.
    if command == "generate":
        handle = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=app_dir,
            prefix="run_config_generate_", suffix=".yaml", delete=False,
        )
        target = handle.name
    else:
        target = os.path.join(app_dir, f"run_config_{command}.yaml")
        handle = open(target, "w", encoding="utf-8")
    with handle:
        yaml.safe_dump(submitted, handle, sort_keys=True)
    # test.sh runs the verifier under `umask 077`, which would leave this file
    # 0600 root. The child executes as an unprivileged account inside the jail,
    # so it could not read its own run: block and every phase failed with the
    # config reported as missing its run: mapping. The file carries the agent's
    # own parameters plus grader-chosen paths the child is given anyway, so it
    # is world-readable on purpose; nothing secret is routed through it.
    os.chmod(target, 0o644)
    return target


def _run_prepare_impl(
    app_dir: str,
    data_dir: str,
    work_dir: str,
    budget_sec: float,
) -> dict:
    """Run the optional preparation phase under its own wall.

    Preparation writes only to work_dir. It is deliberately not given the model
    directory: the verifier requires that to be empty when training starts, so
    the scored weights are provably produced by train alone.
    """
    app_dir = os.path.abspath(app_dir)
    data_dir = os.path.abspath(data_dir)
    work_dir = os.path.abspath(work_dir)
    if not os.path.isdir(data_dir):
        return {
            "ok": False,
            "error": f"prescribed corpus missing at {data_dir}",
            "timed_out": False,
            "wall_s": 0.0,
            "stderr_tail": "",
        }
    _make_phase_dir(work_dir)
    extra_env = {
        "TASK_RETRAIN_PREP_BUDGET_SEC": str(int(budget_sec)),
        "HOME": "/tmp",
        "XDG_CACHE_HOME": "/tmp/.cache",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    run_config = _compose_run_config(
        app_dir,
        "prepare",
        {"data_dir": data_dir, "work_dir": work_dir},
        output_dir=work_dir,
    )
    return _run_interface(
        app_dir,
        ["prepare", "--config", run_config],
        _child_env(extra_env),
        budget_sec,
        output_dir=work_dir,
    )


def run_prepare(
    app_dir: str,
    data_dir: str,
    work_dir: str,
    budget_sec: float,
) -> dict:
    return _run_prepare_impl(app_dir, data_dir, work_dir, budget_sec)


def _run_training_impl(
    app_dir: str,
    data_dir: str,
    model_dir: str,
    seed: int,
    budget_sec: float,
    work_dir: "str | None" = None,
) -> dict:
    app_dir = os.path.abspath(app_dir)
    data_dir = os.path.abspath(data_dir)
    model_dir = os.path.abspath(model_dir)
    if not os.path.isdir(data_dir):
        return {
            "ok": False,
            "error": f"prescribed corpus missing at {data_dir}",
            "timed_out": False,
            "wall_s": 0.0,
            "stderr_tail": "",
        }
    _make_phase_dir(model_dir)
    extra_env = {
        "TASK_RETRAIN_BUDGET_SEC": str(int(budget_sec)),
        "TASK_FIT_BUDGET_SEC": str(_FIT_BUDGET_SEC),
        "HOME": "/tmp",
        "XDG_CACHE_HOME": "/tmp/.cache",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    run_values = {"data_dir": data_dir, "out_dir": model_dir, "seed": int(seed)}
    if work_dir:
        run_values["work_dir"] = os.path.abspath(work_dir)
    run_config = _compose_run_config(
        app_dir, "train", run_values, output_dir=model_dir
    )
    result = _run_interface(
        app_dir,
        ["train", "--config", run_config],
        _child_env(extra_env),
        budget_sec,
        output_dir=model_dir,
    )
    if result.get("ok"):
        tree_error = _seal_regular_tree(model_dir)
        if tree_error:
            result["ok"] = False
            result["error"] = f"invalid terminal model: {tree_error}"
    return result


def run_training(
    app_dir: str,
    data_dir: str,
    model_dir: str,
    seed: int,
    budget_sec: float,
    work_dir: "str | None" = None,
) -> dict:
    return _run_training_impl(
        app_dir, data_dir, model_dir, seed, budget_sec, work_dir
    )


def _run_generate_impl(
    app_dir: str,
    out_dir: str,
    n: int,
    seed: int,
    model_dir: "str | None",
    timeout_sec: float,
    *,
    gpu: "str | None" = None,
) -> dict:
    app_dir = os.path.abspath(app_dir)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    run_values = {"n": int(n), "seed": int(seed), "out_dir": out_dir}
    if model_dir:
        model_dir = os.path.abspath(model_dir)
        run_values["model_dir"] = model_dir
    run_config = _compose_run_config(
        app_dir, "generate", run_values, output_dir=out_dir
    )
    argv = ["generate", "--config", run_config]
    extra_env = {
        "HOME": "/tmp",
        "XDG_CACHE_HOME": "/tmp/.cache",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    if gpu is not None:
        # Per-child assignment: mutating os.environ here would race with the
        # other generation threads and redirect their CUDA work.
        extra_env["CUDA_VISIBLE_DEVICES"] = gpu
    result = _run_interface(
        app_dir,
        argv,
        _child_env(extra_env),
        timeout_sec,
        output_dir=out_dir,
    )
    structures_path = os.path.join(out_dir, "structures.json")
    result["structures_path"] = structures_path
    if result["ok"]:
        output_error = _regular_bounded_file(
            structures_path, _MAX_STRUCTURES_JSON_BYTES
        )
        if output_error:
            result["ok"] = False
            result["error"] = f"invalid structures.json: {output_error}"
    return result


def run_generate(
    app_dir: str,
    out_dir: str,
    n: int,
    seed: int,
    model_dir: "str | None",
    timeout_sec: float,
    *,
    gpu: "str | None" = None,
) -> dict:
    return _run_generate_impl(
        app_dir, out_dir, n, seed, model_dir, timeout_sec, gpu=gpu
    )


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: step_2_runner.py <app_dir> <out_dir> <n> <seed>")
    response = run_generate(
        sys.argv[1],
        sys.argv[2],
        int(sys.argv[3]),
        int(sys.argv[4]),
        model_dir=None,
        timeout_sec=1200.0,
    )
    print(json.dumps(response, indent=2))
