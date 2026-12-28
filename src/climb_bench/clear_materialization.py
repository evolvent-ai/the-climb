"""Materialize independent Harbor reporting tests from canonical policy bytes.

Call this on an exported task copy. Build staging must restore its scientific
shell before copying tests into an image; the outer shell is upload-only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import shutil
import tomllib

from .clear_native import MODEL_X, _bundle_binding, model_x_reporting_payload, reporting_spec_sha256
from .clear_policy import POLICY_SHA256, POLICY_VERSION, get_task_policy


BUNDLE = Path("tests/ladder/strict_clear")
MANIFEST = "reporting_manifest.json"
SOURCE_CATALOG = "clear_reporting_sources.json"
MICRO_INSTALLED_LOCK_SHA256 = "dbd574547bc36e6a1f20f7c66c7a1ede360c41afb547714e1608be975c1ca7c4"


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _wrapper(task: str, grader_dir: str) -> bytes:
    fixed_log = task.rsplit("/", 1)[-1] in {
        "molecular_activity_prediction", "chip_design_flow_optimization",
        "chip_design_microarchitecture_optimization",
    }
    log_assignment = "REPORT_LOG=/logs/verifier" if fixed_log else 'REPORT_LOG="${LOG_DIR:-/logs/verifier}"'
    wrapper = ('''#!/usr/bin/env bash
# Independent strict-clear reporting upload; scientific shell bytes are saved.
set -uo pipefail
REPORT_TESTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORT_BUNDLE="$REPORT_TESTS/ladder/strict_clear"
LOG_ASSIGNMENT
REPORT_GRADER=GRADER_LITERAL
# The manifest names the actual protected scientific root. Uploaded tests
# contain this outer wrapper; receipts and overlays belong to the grader.
SCIENTIFIC_TESTS="$REPORT_GRADER"
REPORT_PY=/usr/bin/python3
for _py in /usr/bin/python3 /usr/local/bin/python3 /opt/fib-venv/bin/python /opt/conda/envs/py312/bin/python3 /opt/conda/bin/python3; do
    if [ -x "$_py" ]; then REPORT_PY="$_py"; break; fi
done
unset _py
mkdir -p "$REPORT_LOG"
if [ -e "$REPORT_LOG/scientific_output" ] || [ -e "$REPORT_LOG/clear_snapshot.json" ] || [ -e "$REPORT_LOG/clear_unavailable.json" ]; then
    echo 'strict-clear reporting requires a fresh native output directory' >&2
    exit 2
fi
REPORT_AUTH=$("$REPORT_PY" -I -B "$REPORT_BUNDLE/clear_native.py" \
    --prepare --task TASK_LITERAL --log-dir "$REPORT_LOG" \
    --tests-dir "$SCIENTIFIC_TESTS" --grader-dir "$REPORT_GRADER" \
    --bundle "$REPORT_BUNDLE" 2>"$REPORT_LOG/clear_reporting_stderr.log")
PREPARE_RC=$?
if [ "$PREPARE_RC" -ne 0 ]; then REPORT_AUTH=; fi
CLIMB_STRICT_CLEAR_FINAL="$REPORT_AUTH" TESTS_DIR="$SCIENTIFIC_TESTS" /bin/bash "$REPORT_BUNDLE/scientific-test.sh"
SCIENCE_RC=$?
unset REPORT_AUTH
if [ "$PREPARE_RC" -eq 0 ]; then
"$REPORT_PY" -I -B "$REPORT_BUNDLE/clear_native.py" \
    --task TASK_LITERAL --log-dir "$REPORT_LOG" \
    --tests-dir "$SCIENTIFIC_TESTS" --grader-dir "$REPORT_GRADER" \
    --bundle "$REPORT_BUNDLE" --science-exit "$SCIENCE_RC" 2>"$REPORT_LOG/clear_reporting_stderr.log"
REPORT_RC=$?
else
    REPORT_RC=$PREPARE_RC
fi
if [ "$REPORT_RC" -ne 0 ]; then
    cat "$REPORT_LOG/clear_reporting_stderr.log" >&2
    # This fallback needs only stdlib, so a missing helper cannot leave old
    # flags publicly labelled as the strict policy. Preserve scientific bytes.
    "$REPORT_PY" -I -B - "$REPORT_LOG" "$REPORT_BUNDLE/reporting_manifest.json" "$SCIENCE_RC" <<'PY_FALLBACK'
import hashlib
import json
from pathlib import Path
import sys
log, manifest_path = map(Path, sys.argv[1:3])
science_exit = int(sys.argv[3])
manifest = json.loads(manifest_path.read_text())
audit = log / 'scientific_output'
audit.mkdir(exist_ok=True)
flags = {f'l{level}_clear': None for level in (1, 2, 3)}
public = {**flags, 'clear_policy': manifest['clear_policy'],
          'clear_policy_sha256': manifest['clear_policy_sha256'], 'clear_status': 'reporter_failed'}
for name in ('reward.json', 'reward_detail.json'):
    path = log / name
    if path.is_file():
        raw = path.read_bytes()
        saved = audit / name
        if not saved.exists():
            saved.write_bytes(raw)
        value = json.loads(raw)
        if name == 'reward_detail.json':
            path.write_text(json.dumps({**value, **public}, indent=2, allow_nan=False) + '\\n')
if not (log / 'reward_detail.json').exists():
    (log / 'reward_detail.json').write_text(json.dumps(public, indent=2) + '\\n')
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in audit.iterdir()
          if p.name in ('reward.json', 'reward_detail.json') and p.is_file()}
observed = {name: hashlib.sha256((manifest_path.parent / name).read_bytes()).hexdigest()
            if (manifest_path.parent / name).is_file() else None for name in manifest['files']}
report = {'schema_version': 'climb.clear-native-unavailable/v1', **public,
          'science_exit_code': science_exit,
          'execution_status': 'execution_failure' if science_exit else 'completed',
          'helper_source_sha256': manifest['files']['clear_policy.py'],
          'adapter_source_sha256': manifest['files']['clear_native.py'],
          'scientific_output_sha256': hashes,
          'reporting_payload_observed_sha256': observed,
          'native_inputs': {'candidate': None, 'references': dict.fromkeys(('l1','l2','l3')),
                            'valid': None, 'eligible': dict.fromkeys(('l1','l2','l3'))},
          'task': manifest['task'], 'unavailable_reasons': {
              level: ['native reporting failed; see clear_reporting_stderr.log'] for level in ('l1','l2','l3')}}
(log / 'clear_snapshot.json').unlink(missing_ok=True)
(log / 'clear_unavailable.json').write_text(json.dumps(report, indent=2) + '\\n')
PY_FALLBACK
    if [ "$SCIENCE_RC" -ne 0 ]; then exit "$SCIENCE_RC"; fi
    exit "$REPORT_RC"
fi
exit "$SCIENCE_RC"
'''.replace("TASK_LITERAL", shlex.quote(task)).replace("GRADER_LITERAL", shlex.quote(grader_dir))
       .replace("LOG_ASSIGNMENT", log_assignment)).encode()
    if task not in {
        "tasks/statistics_optimization/conformal_selection",
        "tasks/ee/chip_design_microarchitecture_optimization",
    }:
        return wrapper
    # Upload-only evidence collection. The protected scientific shell, its
    # clocks, and every exit (including reporter failure) retain their behavior.
    collector = r'''REPORT_EVIDENCE_ATTEMPT=
REPORT_EVIDENCE() {
    "$REPORT_PY" -I -B - "$1" TASK_LITERAL "$SCIENTIFIC_TESTS" "$REPORT_LOG" "$REPORT_EVIDENCE_ATTEMPT" 2>/dev/null <<'PY_FINAL_EVIDENCE'
import hashlib
import json
import os
import signal
import stat
import sys
import uuid

action, task, science, log, attempt = sys.argv[1:]
micro = task == 'tasks/ee/chip_design_microarchitecture_optimization'
source = '/var/lib/task-noc/evaluations' if micro else science
MiB = 1024 * 1024
reserve = 16 * MiB
aggregate = (32 if micro else 136) * MiB
# Result and core receipt come first when the aggregate ceiling is reached.
objects = ([(name, 8 * MiB) for name in (
    'result.json', 'run/receipt.json', 'request.json', 'retention.json',
    'retention_worker.json', 'controller/receipt.json',
    'retention_controller/receipt.json', 'run/physical_progress.json',
    'run/rtl/rtl_identity.json', 'run/network_context/context.json',
)] if micro else [('private/final-evaluation.json', 8 * MiB),
                  ('private/final-evaluation.source.tar.gz', 128 * MiB)])
DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


class Unavailable(Exception):
    pass


def directory(path, parent=None, create=False):
    fd = os.open('/', DIR) if parent is None else os.dup(parent)
    try:
        for part in path.split('/'):
            if not part:
                continue
            if part in ('.', '..'):
                raise Unavailable('unsafe_path')
            made = False
            if create:
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                    made = True
                except FileExistsError:
                    pass
            child = os.open(part, DIR, dir_fd=fd)
            os.close(fd)
            fd = child
            if made:
                os.fchmod(fd, 0o700)
        return fd
    except BaseException:
        os.close(fd)
        raise


def regular(parent, name):
    prefix, _, leaf = name.rpartition('/')
    fd = directory(prefix, parent)
    try:
        result = os.open(leaf, READ, dir_fd=fd)
    finally:
        os.close(fd)
    if not stat.S_ISREG(os.fstat(result).st_mode):
        os.close(result)
        raise Unavailable('not_regular')
    return result


def identity(info):
    return [info.st_dev, info.st_ino]


def signature(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def snapshot():
    try:
        fd = directory(source)
    except FileNotFoundError:
        if micro:
            return {'root': None, 'children': {}}
        raise
    try:
        value = {'root': identity(os.fstat(fd))}
        if micro:
            children = {}
            with os.scandir(fd) as entries:
                for count, entry in enumerate(entries, 1):
                    if count > 256:
                        raise Unavailable('snapshot_limit')
                    if entry.name.startswith('evaluation-'):
                        info = entry.stat(follow_symlinks=False)
                        if not stat.S_ISDIR(info.st_mode):
                            raise Unavailable('unsafe_evaluation')
                        children[entry.name] = [*identity(info), info.st_mtime_ns, info.st_ctime_ns]
            value['children'] = children
        else:
            value['objects'] = {}
            for name, _ in objects:
                try:
                    item = regular(fd, name)
                except FileNotFoundError:
                    value['objects'][name] = None
                else:
                    try:
                        value['objects'][name] = signature(os.fstat(item))
                    finally:
                        os.close(item)
        if len(json.dumps(value).encode()) > MiB:
            raise Unavailable('snapshot_limit')
        return value
    finally:
        os.close(fd)


def save():
    raw = (json.dumps(state, sort_keys=True, separators=(',', ':')) + '\n').encode()
    if len(raw) > MiB:
        raise Unavailable('manifest_limit')
    temporary = '.manifest-' + uuid.uuid4().hex
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
                 dir_fd=sink)
    with os.fdopen(fd, 'wb') as output:
        os.fchmod(output.fileno(), 0o600)
        output.write(raw)
    os.replace(temporary, 'manifest.json', src_dir_fd=sink, dst_dir_fd=sink)


def copy_object(root, name, limit, remaining):
    row = {'status': 'copy_incomplete', 'limit_bytes': limit}
    state['objects'][name] = row
    save()
    src = dst = parent = None
    leaf = name.rsplit('/', 1)[-1]
    partial = leaf + '.partial'
    try:
        src = regular(root, name)
        observed = signature(os.fstat(src))
        size = observed[2]
        row['source_bytes'] = size
        if not micro and observed == state['before']['objects'][name]:
            row['status'] = 'stale'
        elif size > limit:
            row['status'] = 'oversized'
        elif size > remaining:
            row['status'] = 'aggregate_limit'
        else:
            space = os.fstatvfs(sink)
            if space.f_bavail * space.f_frsize < size + reserve:
                row['status'] = 'space_reserve'
            else:
                parent = directory(name.rpartition('/')[0], sink, create=True)
                dst = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                              0o600, dir_fd=parent)
                os.fchmod(dst, 0o600)
                digest = hashlib.sha256()
                retained = 0
                while retained < size:
                    chunk = os.read(src, min(MiB, size - retained))
                    if not chunk:
                        raise Unavailable('changed')
                    digest.update(chunk)
                    retained += len(chunk)
                    view = memoryview(chunk)
                    while view:
                        written = os.write(dst, view)
                        if written <= 0:
                            raise OSError('short write')
                        view = view[written:]
                if signature(os.fstat(src)) != observed:
                    raise Unavailable('changed')
                check = regular(root, name)
                try:
                    if signature(os.fstat(check)) != observed:
                        raise Unavailable('changed')
                finally:
                    os.close(check)
                os.close(dst)
                dst = None
                os.rename(partial, leaf, src_dir_fd=parent, dst_dir_fd=parent)
                row.update(status='copied', retained_bytes=size, sha256=digest.hexdigest())
                remaining -= size
    except FileNotFoundError:
        row['status'] = 'missing'
    except Unavailable as error:
        row['status'] = str(error)
    except TimeoutError:
        raise
    except OSError as error:
        row.update(status='io_error', errno=error.errno)
    finally:
        for fd in (src, dst):
            if fd is not None:
                os.close(fd)
        if parent is not None:
            try:
                os.unlink(partial, dir_fd=parent)
            except FileNotFoundError:
                pass
            finally:
                os.close(parent)
    save()
    return remaining


def expired(signum, frame):
    raise TimeoutError


sink = root = log_fd = None
state = None
os.umask(0o077)
signal.signal(signal.SIGALRM, expired)
signal.setitimer(signal.ITIMER_REAL, 1 if action == 'begin' else 5)
try:
    log_fd = directory(log)
    if action == 'begin':
        attempt = 'private_final_evidence_' + uuid.uuid4().hex
        os.mkdir(attempt, 0o700, dir_fd=log_fd)
        sink = directory(attempt, log_fd)
        os.fchmod(sink, 0o700)
        state = {'schema_version': 'climb.private-final-evidence/v1', 'task': task,
                 'attempt_id': attempt, 'complete': False, 'status': 'begin_incomplete',
                 'aggregate_limit_bytes': aggregate, 'reserve_bytes': reserve,
                 'begin_seconds': 1, 'collect_seconds': 5, 'objects': {}}
        save()
        state['before'] = snapshot()
        state['status'] = 'ready'
        save()
        print(attempt)
    elif action == 'collect' and attempt.startswith('private_final_evidence_') and '/' not in attempt:
        sink = directory(attempt, log_fd)
        info = os.fstat(sink)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise Unavailable('unsafe_sink')
        fd = regular(sink, 'manifest.json')
        with os.fdopen(fd, 'rb') as input_file:
            raw = input_file.read(MiB + 1)
        if len(raw) > MiB:
            raise Unavailable('manifest_limit')
        state = json.loads(raw)
        if state['status'] != 'ready' or state['task'] != task or state['attempt_id'] != attempt:
            raise Unavailable('invalid_begin')
        state['status'] = 'collecting'
        save()
        if micro:
            after = snapshot()
            before = state['before']
            if (before['root'] is not None and before['root'] != after['root']
                    or any(after['children'].get(name) != info for name, info in before['children'].items())):
                raise Unavailable('identity_changed')
            added = after['children'].keys() - before['children'].keys()
            if len(added) != 1:
                raise Unavailable('no_new_evaluation' if not added else 'ambiguous_evaluation')
            selected = added.pop()
            state['evaluation'] = selected
            parent = directory(source)
            try:
                if identity(os.fstat(parent)) != after['root']:
                    raise Unavailable('identity_changed')
                root = directory(selected, parent)
            finally:
                os.close(parent)
            info = os.fstat(root)
            if [*identity(info), info.st_mtime_ns, info.st_ctime_ns] != after['children'][selected]:
                raise Unavailable('identity_changed')
        else:
            root = directory(source)
            if identity(os.fstat(root)) != state['before']['root']:
                raise Unavailable('identity_changed')
        remaining = aggregate
        for name, limit in objects:
            remaining = copy_object(root, name, limit, remaining)
        check = directory(source)
        try:
            if identity(os.fstat(check)) != (after['root'] if micro else state['before']['root']):
                raise Unavailable('identity_changed')
        finally:
            os.close(check)
        if micro and snapshot() != after:
            raise Unavailable('identity_changed')
        state['complete'] = all(row['status'] == 'copied' for row in state['objects'].values())
        state['status'] = 'complete' if state['complete'] else 'incomplete'
        save()
except Exception as error:
    signal.setitimer(signal.ITIMER_REAL, 0)
    if state is not None:
        state['complete'] = False
        state['status'] = (str(error) if isinstance(error, Unavailable) else
                           'timeout' if isinstance(error, TimeoutError) else 'collection_error')
        if state['status'] == 'identity_changed':
            # A changed association cannot label copied bytes as final evidence.
            for name, row in state['objects'].items():
                if row['status'] == 'copied':
                    try:
                        parent = directory(name.rpartition('/')[0], sink)
                        try:
                            os.unlink(name.rsplit('/', 1)[-1], dir_fd=parent)
                        finally:
                            os.close(parent)
                        row.clear()
                        row['status'] = 'identity_changed'
                    except (OSError, Unavailable):
                        row['status'] = 'identity_changed_unremoved'
        try:
            save()
        except Exception:
            pass
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
    for fd in (sink, root, log_fd):
        if fd is not None:
            os.close(fd)
PY_FINAL_EVIDENCE
}
REPORT_EVIDENCE_ATTEMPT=$(REPORT_EVIDENCE begin) || REPORT_EVIDENCE_ATTEMPT=
REPORT_EVIDENCE_EXIT() {
    REPORT_EXIT=$?
    trap - EXIT
    if [ -n "$REPORT_EVIDENCE_ATTEMPT" ]; then
        REPORT_EVIDENCE collect >/dev/null 2>&1 || :
    fi
    exit "$REPORT_EXIT"
}
trap REPORT_EVIDENCE_EXIT EXIT
'''
    return wrapper.replace(
        b'CLIMB_STRICT_CLEAR_FINAL="$REPORT_AUTH" TESTS_DIR=',
        collector.replace("TASK_LITERAL", shlex.quote(task)).encode()
        + b'CLIMB_STRICT_CLEAR_FINAL="$REPORT_AUTH" TESTS_DIR=',
        1,
    )


def _read_manifest(task_dir: Path) -> dict | None:
    bundle = task_dir / BUNDLE
    if not bundle.exists():
        return None
    manifest = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "climb.strict-clear-reporting/v1":
        raise ValueError("Unrecognized strict-clear reporting bundle")
    if manifest["task"] == MODEL_X or "accepted_metadata" in manifest:
        # Reuse and clean-build restore must enforce the same evidence boundary.
        _bundle_binding(bundle)
    files = manifest["files"]
    required = {"clear_policy.py", "clear_policy.json", "clear_native.py", "scientific-test.sh"}
    micro = manifest["task"].endswith("/chip_design_microarchitecture_optimization")
    if not micro:
        required.add(SOURCE_CATALOG)
    if "producer" in manifest:
        required.add("producer.py")
    if "accepted_metadata" in manifest:
        required.update("accepted_metadata/" + row["path"] for row in manifest["accepted_metadata"]["files"])
    if set(files) != required:
        raise ValueError("Incomplete or undeclared reporting bundle")
    if micro and ("producer" in manifest or "accepted_metadata" in manifest
                  or manifest["scientific_grader_dir"] != "/opt/task_grader/noc/tests"):
        raise ValueError("Invalid Micro reporting bundle boundary")
    if any(p.is_symlink() for p in bundle.rglob("*")) or bundle.is_symlink():
        raise ValueError("Changed reporting bundle contains a symlink")
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    if actual != required | {MANIFEST}:
        raise ValueError("Incomplete or undeclared reporting bundle")
    for path in bundle.rglob("*"):
        if path.is_dir() and not any(Path(name).is_relative_to(path.relative_to(bundle)) for name in required):
            raise ValueError("Undeclared reporting bundle directory")
    for name, digest in manifest["files"].items():
        path = bundle / name
        relative = Path(name)
        if (relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name or path.is_symlink()
                or any(parent.is_symlink() for parent in path.parents)
                or _sha(path.read_bytes()) != digest):
            raise ValueError(f"Changed reporting bundle file: {name}")
    shell = task_dir / "tests/test.sh"
    if shell.is_symlink() or _sha(shell.read_bytes()) != manifest["wrapper_sha256"]:
        raise ValueError("Outer reporting shell differs from its manifest")
    if files["scientific-test.sh"] != manifest["scientific_files"]["test.sh"]:
        raise ValueError("Saved scientific shell differs from its binding")
    for name, digest in manifest["scientific_files"].items():
        if name != "test.sh" and _sha((task_dir / "tests" / name).read_bytes()) != digest:
            raise ValueError("Changed scientific source in reporting export: " + name)
    return manifest


def _micro_source_binding(
    task_dir: Path, manifest: dict | None, *, runtime_dir: Path | None = None,
    verify_only: bool = False,
) -> None:
    """Verify the pinned scientific shell and maintain historical export bindings."""
    runtime = runtime_dir if runtime_dir is not None else task_dir / "environment/task_runtime"
    path = runtime / "source-bindings.json"
    if not path.is_file():
        raise ValueError("Micro export requires its complete current runtime source binding")
    current = json.loads(path.read_text())
    lock_path = path.with_name("installed-lock.json")
    raw_lock = lock_path.read_bytes()
    if (_sha(raw_lock) != MICRO_INSTALLED_LOCK_SHA256
            or current["parent_lock_sha256"] != MICRO_INSTALLED_LOCK_SHA256):
        raise ValueError("Micro historical installed lock differs from the current parent")
    lock = json.loads(raw_lock)
    if manifest is not None and (manifest["files"]["scientific-test.sh"] != lock["task_files"]["tests/test.sh"]
                                 or manifest["scientific_files"]["test.sh"] != lock["task_files"]["tests/test.sh"]):
        raise ValueError("Micro saved scientific shell differs from its installed parent")
    if manifest is not None:
        expected_wrapper = _wrapper(manifest["task"], manifest["scientific_grader_dir"])
        if manifest["wrapper_sha256"] != _sha(expected_wrapper):
            raise ValueError("Micro reporting shell differs from the canonical wrapper")
    if verify_only:
        return
    if manifest is None:
        if current.pop("reporting_files", None) is None:
            return
    else:
        config = task_dir / "task.toml"
        if config.is_file():
            runtime_options = tomllib.loads(config.read_text()).get("metadata", {}).get("runtime", {})
            if runtime_options.get("research_budget") is True:
                return
        rows = {"tests/test.sh": manifest["wrapper_sha256"]}
        for name in (*manifest["files"], MANIFEST):
            relative = (BUNDLE / name).as_posix()
            rows[relative] = _sha((task_dir / relative).read_bytes())
        current["reporting_files"] = rows
    current["files"]["tests/test.sh"] = _sha((task_dir / "tests/test.sh").read_bytes())
    path.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


def materialize_reporting_tests(
    task_dir: Path, task: str, *, grader_dir: str | None = None,
) -> dict:
    """Add a real uploaded adapter to a task-only export, preserving science.

    The installed scientific grader is /opt/task_grader except Micro's nested
    tree. An explicit absolute ``grader_dir`` supports verified installations
    and isolated delivery tests. No image is built or published here.
    """
    rule = get_task_policy(task)
    canonical = rule["original_spec"]["path"].removesuffix("/tests/ladder/spec.json")
    existing = _read_manifest(task_dir)
    if existing is not None:
        if existing["task"] != canonical or existing["clear_policy_sha256"] != POLICY_SHA256:
            raise ValueError("Existing reporting export has a different task or policy")
        if grader_dir is not None and existing["scientific_grader_dir"] != grader_dir:
            raise ValueError("Existing reporting export has a different scientific grader directory")
        for name in ("clear_policy.py", "clear_policy.json", "clear_native.py"):
            if existing["files"][name] != _sha((Path(__file__).parent / name).read_bytes()):
                raise ValueError("Existing reporting export carries different canonical reporting source")
        if SOURCE_CATALOG in existing["files"] and existing["files"][SOURCE_CATALOG] != _sha((Path(__file__).parent / SOURCE_CATALOG).read_bytes()):
            raise ValueError("Existing reporting export carries different canonical reporting source")
        if canonical == "tasks/multimodal_ai/gaussian_surface_recon":
            catalog = json.loads((Path(__file__).parent / SOURCE_CATALOG).read_text())
            if (existing["original_spec_sha256"] != rule["original_spec"]["sha256"]
                    or existing["scientific_files"]["ladder/spec.json"] != reporting_spec_sha256(
                        canonical, rule["original_spec"]["sha256"], catalog)):
                raise ValueError("Existing Gaussian reporting export differs from the frozen spec binding")
        if canonical.endswith("/chip_design_microarchitecture_optimization"):
            _micro_source_binding(task_dir, existing, verify_only=True)
        return existing
    if grader_dir is None:
        grader_dir = "/opt/task_grader/noc/tests" if canonical.endswith("/chip_design_microarchitecture_optimization") else "/opt/task_grader"
    if not Path(grader_dir).is_absolute():
        raise ValueError("Scientific grader directory must be absolute")
    if canonical.endswith("/chip_design_microarchitecture_optimization") and grader_dir != "/opt/task_grader/noc/tests":
        raise ValueError("Micro reporting requires its actual nested scientific grader")
    shell = task_dir / "tests/test.sh"
    if shell.is_symlink():
        raise ValueError("Scientific shell must be a regular file")
    original = shell.read_bytes()
    mode = shell.stat().st_mode & 0o777
    spec = task_dir / "tests/ladder/spec.json"
    source = Path(__file__).parent
    catalog = json.loads((source / SOURCE_CATALOG).read_text())
    expected_spec = reporting_spec_sha256(canonical, rule["original_spec"]["sha256"], catalog)
    accepted, payload = None, {}
    if canonical == MODEL_X:
        accepted, payload = model_x_reporting_payload(task_dir / "tests", expected_spec, catalog)
    elif _sha(spec.read_bytes()) != expected_spec:
        raise ValueError("Scientific spec differs from the frozen task binding")
    bundle = task_dir / BUNDLE
    bundle.mkdir(exist_ok=False)
    producer = catalog["producers"].get(canonical)
    files = {}
    names = ["clear_policy.py", "clear_policy.json", "clear_native.py"]
    if not canonical.endswith("/chip_design_microarchitecture_optimization"):
        names.append(SOURCE_CATALOG)
    for name in names:
        raw = (source / name).read_bytes()
        (bundle / name).write_bytes(raw)
        files[name] = _sha(raw)
    if producer is not None:
        raw = (task_dir / "tests" / producer["path"]).read_bytes()
        if _sha(raw) != producer["producer_sha256"]:
            raise ValueError("Task export does not contain the reviewed reporting producer")
        for name, digest in producer.get("source_dependencies", {}).items():
            if _sha((task_dir / "tests" / name).read_bytes()) != digest:
                raise ValueError("Task export does not contain the reviewed producer dependency: " + name)
        (bundle / "producer.py").write_bytes(raw)
        files["producer.py"] = _sha(raw)
    for name, raw in payload.items():
        relative = "accepted_metadata/" + name
        path = bundle / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        files[relative] = _sha(raw)
    (bundle / "scientific-test.sh").write_bytes(original)
    (bundle / "scientific-test.sh").chmod(mode)
    files["scientific-test.sh"] = _sha(original)
    wrapper = _wrapper(canonical, grader_dir)
    manifest = {
        "schema_version": "climb.strict-clear-reporting/v1", "task": canonical,
        "clear_policy": POLICY_VERSION, "clear_policy_sha256": POLICY_SHA256,
        "scientific_grader_dir": grader_dir, "scientific_shell_mode": mode,
        "original_spec_sha256": rule["original_spec"]["sha256"],
        "files": files, "wrapper_sha256": _sha(wrapper),
        "scientific_files": {name: _sha((task_dir / "tests" / name).read_bytes())
                             for name in ("test.sh", "verify.py", "ladder/spec.json")},
    }
    if producer is not None:
        manifest["producer"] = producer
        manifest["scientific_files"][producer["path"]] = producer["producer_sha256"]
        manifest["scientific_files"].update(producer.get("source_dependencies", {}))
    if accepted is not None:
        manifest["accepted_metadata"] = accepted
    (bundle / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shell.write_bytes(wrapper)
    shell.chmod(mode | 0o100)
    if canonical.endswith("/chip_design_microarchitecture_optimization"):
        _micro_source_binding(task_dir, manifest)
    return manifest


def restore_scientific_tests(task_dir: Path, *, runtime_dir: Path | None = None) -> bool:
    """Restore a copied task for image staging; never bake the outer wrapper.

    Return False for an ordinary scientific tree. Verify reporting bytes before
    restoring so build staging cannot silently accept a modified saved shell.
    ``runtime_dir`` names Micro's flattened environment in a build context.
    """
    manifest = _read_manifest(task_dir)
    if manifest is None:
        return False
    micro = manifest["task"].endswith("/chip_design_microarchitecture_optimization")
    if micro:
        _micro_source_binding(task_dir, manifest, runtime_dir=runtime_dir, verify_only=True)
    bundle = task_dir / BUNDLE
    shell = task_dir / "tests/test.sh"
    shell.write_bytes((bundle / "scientific-test.sh").read_bytes())
    shell.chmod(manifest["scientific_shell_mode"])
    shutil.rmtree(bundle)
    if micro:
        _micro_source_binding(task_dir, None, runtime_dir=runtime_dir)
    return True
