"""Command-line entry point for task validation, preparation, and inspection."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

from .aggregate import load_rewards, search_lift, summarize
from .image_names import IMAGE_NAMESPACE, image_repository, source_args
from .reference_evidence import MANIFEST, load_reference_evidence, token_from_build_secrets
from .validate import empty_submodules, validate_task


def _cmd_validate(args: argparse.Namespace) -> int:
    targets = [Path(p) for p in args.paths]
    # If a path is itself a task dir, validate it; otherwise recurse to find
    # task roots without descending into their contents (works for tasks/,
    # tasks/kernels/, tasks/kernels/hot_kernel_autotune/ alike).
    expanded: list[Path] = []
    seen: set[Path] = set()
    for t in targets:
        if (t / "task.toml").is_file():
            if t not in seen:
                expanded.append(t)
                seen.add(t)
        elif t.is_dir():
            task_dirs: list[Path] = []
            for directory, subdirs, _ in os.walk(t):
                task_dir = Path(directory)
                if (task_dir / "task.toml").is_file():
                    task_dirs.append(task_dir)
                    subdirs.clear()
            for task_dir in sorted(task_dirs):
                if task_dir not in seen:
                    expanded.append(task_dir)
                    seen.add(task_dir)
        else:
            expanded.append(t)
    if not expanded:
        print("no task directories found", file=sys.stderr)
        return 2
    failed = 0
    for task_dir in expanded:
        report = validate_task(task_dir)
        print(report)
        if not report.ok:
            failed += 1
    print(f"\n{len(expanded) - failed}/{len(expanded)} task(s) passed validation")
    return 1 if failed else 0


def _cmd_aggregate(args: argparse.Namespace) -> int:
    def selected_summary(path: str):
        options = {"clear_version": args.clear_version, "cohort_id": args.cohort_id}
        return summarize(load_rewards(path, **options), **options)

    if args.search_on:
        off = selected_summary(args.jobs_dir)
        on = selected_summary(args.search_on)
        print("Search-Off:")
        print(off)
        print("\nSearch-On:")
        print(on)
        print("\nSearch Lift (On - Off):")
        for k, v in search_lift(off, on).items():
            value = f"{v:+.4f}" if v is not None else "unknown"
            print(f"  {k:28s}: {value}")
        return 0
    summary = selected_summary(args.jobs_dir)
    if args.json:
        print(json.dumps(summary.as_dict(), indent=2))
    else:
        print(f"LADDER summary for {args.jobs_dir}:")
        print(summary)
    return 0


def _cmd_export_clear_results(args: argparse.Namespace) -> int:
    from .clear_results import export_clear_results, policy_binding

    try:
        result = export_clear_results(
            args.manifest,
            args.output,
            expected_policy_version=args.clear_version,
            expected_policy_sha256=args.policy_sha256 or policy_binding()["sha256"],
        )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "output": str(Path(args.output).resolve()),
        "cohort_id": result["cohort_id"],
        "clear_policy": result["clear_policy"],
        "records": len(result["records"]),
        "content_sha256": result["content_sha256"],
    }, indent=2))
    return 0


def _cmd_export_task(args: argparse.Namespace) -> int:
    from .clear_materialization import materialize_reporting_tests
    from .clear_policy import POLICY_VERSION, get_task_policy, load_policy_registry

    source, output = Path(args.path).resolve(), Path(args.output).resolve()
    if output.exists() or output.is_relative_to(source):
        print("error: export destination must be new and outside the source task", file=sys.stderr)
        return 2
    if args.clear_version != POLICY_VERSION:
        print(f"error: installed clear policy is {POLICY_VERSION}", file=sys.stderr)
        return 2
    try:
        repo = _find_repo_root(source)
        if repo is None:
            raise ValueError("task export needs its shared source build runtime")
        if not source.is_dir():
            raise ValueError("task export source must be a directory")
        tasks = [source] if (source / "task.toml").is_file() else sorted(
            repo / task for task in load_policy_registry()["tasks"]
            if (repo / task).is_relative_to(source)
        )
        if not tasks:
            raise ValueError("no registered tasks found in the requested source")
        runtime = output / "infra/coresident"
        _copy_export_tree(repo / "infra/coresident", runtime, repo, _CORESIDENT_EXCLUDE)
        for name in ("harbor.local.yaml", "harbor.modal.yaml", "harbor.egateway-modal.yaml",
                     "harbor.cpu-and-single-gpu.yaml", "docker-compose.local.yaml"):
            if (repo / "infra" / name).is_file():
                shutil.copy2(repo / "infra" / name, output / "infra" / name)
        exports = []
        for task_source in tasks:
            config = tomllib.loads((task_source / "task.toml").read_text())
            task = config["task"]["name"].rsplit("/", 1)[-1]
            canonical = Path(get_task_policy(task)["original_spec"]["path"]).parents[2]
            if canonical.is_absolute() or ".." in canonical.parts:
                raise ValueError("policy task path must be canonical and relative")
            if task_source != repo / canonical:
                raise ValueError("task source must use its canonical catalog path")
            task_output = output / canonical
            _copy_export_tree(task_source, task_output, repo)
            manifest = materialize_reporting_tests(task_output, task)
            exports.append({"task": manifest["task"], "path": canonical.as_posix(),
                            "clear_policy": manifest["clear_policy"],
                            "clear_policy_sha256": manifest["clear_policy_sha256"]})
        index = {"schema_version": "climb.task-export/v1", "clear_policy": POLICY_VERSION,
                 "tasks": exports}
        (output / "clear-export.json").write_text(json.dumps(index, indent=2) + "\n")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        if output.exists():
            shutil.rmtree(output)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"path": str(output), **index}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# build-image: assemble the build context (environment/ + _task/) and build a
# local image, or push one directly with buildx. Tasks can then ship a prebuilt
# image pinned in task.toml's native `docker_image` field.
# ---------------------------------------------------------------------------

# Files from infra/coresident/ that are authoring/local-only — not needed at
# runtime inside the container.
_CORESIDENT_EXCLUDE = frozenset(
    {
        "AUTHORING.md",
        "EVALUATION_EVIDENCE.md",
        "README.md",
    }
)


def _find_repo_root(start: Path) -> Path | None:
    """Walk *start* upward to find the repo root (contains infra/coresident/)."""
    cur = start.resolve()
    while True:
        if (cur / "infra" / "coresident").is_dir():
            return cur
        parent = cur.parent
        if parent == cur:
            return None
        cur = parent


def _copy_export_tree(
    source: Path, destination: Path, repo: Path, exclude: frozenset[str] = frozenset(),
) -> None:
    """Copy current tracked source bytes; exported archives need no Git metadata."""
    ignored = {".git", "__pycache__", "_task", *exclude}
    if not (repo / ".git").exists():
        shutil.copytree(source, destination, symlinks=True,
                        ignore=shutil.ignore_patterns(*ignored, "*.pyc"))
        return
    listing = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--recurse-submodules", "-z", "--",
         source.relative_to(repo).as_posix()],
        check=True, capture_output=True,
    ).stdout
    destination.mkdir(parents=True)
    for name in listing.split(b"\0"):
        if not name:
            continue
        original = repo / os.fsdecode(name)
        relative = original.relative_to(source)
        if any(part in ignored for part in relative.parts) or relative.suffix == ".pyc":
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if original.is_symlink():
            target.symlink_to(os.readlink(original))
        elif original.is_dir():
            target.mkdir(exist_ok=True)
        else:
            shutil.copy2(original, target)


def _pin_docker_image(task_toml: Path, digest_ref: str) -> bool:
    """Write the observed image in [environment], preserving surrounding TOML.

    Update an existing pin or commented placeholder; otherwise insert the pin
    after the table header. Return False if the table cannot be located.
    """
    with task_toml.open(encoding="utf-8", newline="") as source:
        text = source.read()
    new_line = f"docker_image = {json.dumps(digest_ref)}"
    header = re.search(
        r"^[ \t]*\[environment\][ \t]*(?:#[^\r\n]*)?(?:\r?\n|$)",
        text, re.MULTILINE,
    )
    if header is None:
        return False
    next_table = re.search(r"^[ \t]*\[", text[header.end():], re.MULTILINE)
    end = header.end() + next_table.start() if next_table else len(text)
    section = text[header.end():end]
    pins = list(re.finditer(
        r'''^([ \t]*)(?:#[ \t]*)?(?:docker_image|"docker_image"|'docker_image')[ \t]*=[ \t]*'''
        r'''(?:"(?:[^"\\\r\n]|\\[^\r\n])*"|'[^'\r\n]*')'''
        r"([ \t]*(?:#[^\r\n]*)?)(?=\r?$)",
        section, re.MULTILINE,
    ))
    pin = next((match for match in pins if not match.group().lstrip().startswith("#")), None)
    if pin is None:
        if "docker_image" in tomllib.loads(text).get("environment", {}):
            return False
        pin = pins[0] if pins else None
    if pin is not None:
        start, stop = header.end() + pin.start(), header.end() + pin.end()
        text = text[:start] + pin.group(1) + new_line + pin.group(2) + text[stop:]
    else:
        newline = "\r\n" if header.group().endswith("\r\n") else "\n"
        separator = "" if header.group().endswith("\n") else newline
        text = text[:header.end()] + separator + new_line + newline + text[header.end():]
    task_toml.write_text(text, encoding="utf-8")
    print(f"[build-image] pinned in {task_toml}: {new_line}")
    return True


def _repository(tag: str) -> str:
    """Strip an image tag without mistaking a registry port for the tag."""
    slash = tag.rfind("/")
    colon = tag.rfind(":")
    return tag[:colon] if colon > slash else tag


def _digest_from_metadata(metadata_file: Path) -> str:
    """Read and validate buildx's pushed manifest digest."""
    try:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read buildx metadata: {exc}") from exc
    digest = metadata.get("containerimage.digest")
    if not isinstance(digest, str) or not re.fullmatch(
        r"sha256:[0-9a-fA-F]{64}", digest
    ):
        raise ValueError("buildx metadata has no valid containerimage.digest")
    return digest.lower()


def _ignore_environment_entries(directory: str, names: list[str]) -> set[str]:
    ignored = set(shutil.ignore_patterns("__pycache__", "*.pyc", "_task")(directory, names))
    for name in names:
        path = Path(directory) / name
        if (path / "coresident").is_dir() and (path / "grader").is_dir():
            ignored.add(name)
    return ignored


def _stage_context(
    task_dir: Path, coresident_dir: Path, ctx: Path, *, archive_token: str | None = None,
) -> None:
    """Assemble the docker build context for *task_dir* into *ctx*."""
    # 1) The task's environment/ contents become the context root, so the
    #    Dockerfile and its COPY sources resolve as usual.
    shutil.copytree(
        task_dir / "environment",
        ctx,
        dirs_exist_ok=True,
        ignore=_ignore_environment_entries,
    )

    # 2) infra/coresident/ → _task/coresident/ (the mechanism).
    shutil.copytree(
        coresident_dir,
        ctx / "_task" / "coresident",
        ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", *sorted(_CORESIDENT_EXCLUDE)
        ),
    )
    shutil.copy2(
        Path(__file__).with_name("metadata.py"), ctx / "_task" / "coresident" / "metadata.py",
    )

    # 3) Build the scientific tests view before giving it the Dockerfile's
    #    _task/grader name. Reporting test.sh is an upload entry, not the
    #    fingerprinted scientific shell to install in the image.
    from .clear_materialization import restore_scientific_tests

    staged_tests = ctx / "_task" / "tests"
    shutil.copytree(
        task_dir / "tests",
        staged_tests,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    restore_scientific_tests(ctx / "_task", runtime_dir=ctx / "task_runtime")
    staged_tests.rename(ctx / "_task" / "grader")

    # Release calibration is trusted grader code. If a task provides a runner
    # outside tests/, freeze it into the same immutable grader image rather
    # than injecting it later from an Actions checkout. Tasks that already
    # ship tests/calibrate_ladder.py keep that image-native implementation.
    calibration_source = task_dir / "solution" / "run_calibration.py"
    calibration_target = ctx / "_task" / "grader" / "calibrate_ladder.py"
    if calibration_source.is_file() and not calibration_target.exists():
        shutil.copy2(calibration_source, calibration_target)

    # Only selected, verified archive objects enter the prepared build context.
    for destination, data in load_reference_evidence(
        task_dir, coresident_dir.parent.parent, ctx / "_task" / "grader",
        token=archive_token,
    ):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)


def _cmd_stage_evidence(args: argparse.Namespace) -> int:
    task_dir = Path(args.path).resolve()
    root = _find_repo_root(task_dir)
    if root is None:
        print("error: cannot locate shared task build context", file=sys.stderr)
        return 2
    output = Path(args.output).absolute()
    try:
        manifest = Path(args.manifest).absolute() if args.manifest else task_dir / MANIFEST
        token = token_from_build_secrets(args.secret) if manifest.exists() else None
        entries = load_reference_evidence(
            task_dir, root, output, token=token,
            manifest_path=manifest if args.manifest else None,
        )
        for destination, data in entries:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
    except (ValueError, OSError) as exc:
        print(f"error: could not stage reference evidence: {exc}", file=sys.stderr)
        return 2
    print(f"staged {len(entries)} reference evidence file(s) at {output}")
    return 0


def _cmd_build_image(args: argparse.Namespace) -> int:
    task_dir = Path(args.path).resolve()
    if not (task_dir / "task.toml").is_file():
        print(
            f"error: {task_dir} does not look like a task directory (no task.toml)",
            file=sys.stderr,
        )
        return 2
    env_dir = task_dir / "environment"
    tests_dir = task_dir / "tests"
    if not env_dir.is_dir():
        print(f"error: {env_dir} not found", file=sys.stderr)
        return 2
    if not tests_dir.is_dir():
        print(f"error: {tests_dir} not found", file=sys.stderr)
        return 2
    for sub in empty_submodules(task_dir):
        print(
            f"error: {sub} is an empty git submodule — "
            f"run: git submodule update --init --recursive",
            file=sys.stderr,
        )
        return 2

    if shutil.which("docker") is None:
        print("error: docker not found on PATH", file=sys.stderr)
        return 2

    repo_root = _find_repo_root(task_dir)
    if repo_root is None:
        print(
            f"error: cannot locate shared build runtime for {task_dir}",
            file=sys.stderr,
        )
        return 2
    coresident_dir = repo_root / "infra" / "coresident"

    tag = args.tag or f"{image_repository(task_dir.name)}:dev"

    # Forward the caller's proxy env as docker's PREDEFINED build args (they
    # only set the RUN env during the build; docker excludes them from image
    # history and layer-cache keys). `docker build` does not inherit client
    # env, so without this, hosts whose direct egress is slow/blocked but that
    # have a fast proxy would crawl through apt/pip layers. A machine-level
    # alternative is the `proxies` key in ~/.docker/config.json.
    proxy_args: list[str] = []
    proxy_args_shown: list[str] = []  # proxy URLs may embed credentials
    for var in (
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
    ):
        if os.environ.get(var):
            proxy_args += ["--build-arg", f"{var}={os.environ[var]}"]
            proxy_args_shown += ["--build-arg", var]

    # HF_ENDPOINT, same rationale one level up: several task Dockerfiles pull
    # revision-pinned dataset repos from the Hub at build time, and on networks
    # far from the Hub's CDN that fetch is the whole build. Measured from a
    # Guangzhou host: sustained throughput on one large object is fine (3.8
    # MB/s), but a 2000-file fetch dies on repeated mid-stream connection
    # resets, while a regional mirror runs 4x faster on the same object. So the
    # override is an AVAILABILITY workaround for one machine, never a default:
    # Dockerfiles must declare `ARG HF_ENDPOINT=https://huggingface.co`, so an
    # unset env leaves CI and every normal host on the canonical Hub. Forwarded
    # rather than baked because a mirror is trusted for the bytes it serves,
    # which is a per-operator decision, not a property of the task.
    if os.environ.get("HF_ENDPOINT"):
        proxy_args += ["--build-arg", f"HF_ENDPOINT={os.environ['HF_ENDPOINT']}"]
        proxy_args_shown += ["--build-arg", f"HF_ENDPOINT={os.environ['HF_ENDPOINT']}"]

    # task.toml is the single source for values baked into the image as build
    # args (Dockerfiles declare the matching `ARG` and ENV it through):
    # [budgets].max_tests → TASK_MAX_TESTS (loop-test budget),
    # [budgets].oracle_timeout_sec → TASK_ORACLE_TIMEOUT_SEC (one oracle run), and
    # [agent].timeout_sec → TASK_AGENT_TIMEOUT_SEC (deadline for the in-jail
    # auto-resume loop, see harness.py). Task Dockerfiles give the ARG a
    # default, so task images always bake a deadline; images without the
    # variable run the agent once.
    toml_args: list[str] = []
    with open(task_dir / "task.toml", "rb") as f:
        task_cfg = tomllib.load(f)
    max_tests = task_cfg.get("budgets", {}).get("max_tests")
    if max_tests is not None:
        toml_args += ["--build-arg", f"TASK_MAX_TESTS={int(max_tests)}"]
    oracle_timeout = task_cfg.get("budgets", {}).get("oracle_timeout_sec")
    if oracle_timeout is not None:
        toml_args += ["--build-arg", f"TASK_ORACLE_TIMEOUT_SEC={int(oracle_timeout)}"]
    agent_timeout = task_cfg.get("agent", {}).get("timeout_sec")
    if agent_timeout is not None:
        toml_args += ["--build-arg", f"TASK_AGENT_TIMEOUT_SEC={int(agent_timeout)}"]

    network_args: list[str] = []
    if network := getattr(args, "network", None):
        network_args = ["--network", network]

    target_args = ["--target", args.target] if getattr(args, "target", None) else []
    recipe_args = [
        part for setting in getattr(args, "build_arg", [])
        for part in ("--build-arg", setting)
    ]

    # BuildKit resolves image-build secrets itself. The host archive stager may
    # read hf_token only; neither path places credentials in arguments or logs.
    secret_args = [
        part for secret in getattr(args, "secret", [])
        for part in ("--secret", secret)
    ]
    secret_args_shown = [
        part for _ in getattr(args, "secret", [])
        for part in ("--secret", "<configured>")
    ]

    # Keep the context and buildx metadata alive through digest parsing.
    with tempfile.TemporaryDirectory(prefix="task_build_") as tmp:
        build_tmp = Path(tmp)
        ctx = build_tmp / "context"
        ctx.mkdir()
        print(f"[build-image] staging context for {task_dir.name} → {ctx}")
        try:
            archive_token = (
                token_from_build_secrets(getattr(args, "secret", []))
                if (task_dir / MANIFEST).exists() else None
            )
            _stage_context(task_dir, coresident_dir, ctx, archive_token=archive_token)
        except (ValueError, OSError) as exc:
            print(f"error: could not stage task build context: {exc}", file=sys.stderr)
            return 2

        if args.push:
            metadata_file = build_tmp / "buildx-metadata.json"
            provenance = source_args(tag)
            build_cmd = [
                "docker",
                "buildx",
                "build",
                *network_args,
                *target_args,
                *secret_args,
                *proxy_args,
                *recipe_args,
                *toml_args,
                *provenance,
                "--push",
                "--metadata-file",
                str(metadata_file),
                "-t",
                tag,
                str(ctx),
            ]
            shown_cmd = [
                "docker",
                "buildx",
                "build",
                *network_args,
                *target_args,
                *secret_args_shown,
                *proxy_args_shown,
                *recipe_args,
                *toml_args,
                *provenance,
                "--push",
                "--metadata-file",
                str(metadata_file),
                "-t",
                tag,
                str(ctx),
            ]
        else:
            build_cmd = [
                "docker",
                "build",
                *network_args,
                *target_args,
                *secret_args,
                *proxy_args,
                *recipe_args,
                *toml_args,
                "-t",
                tag,
                str(ctx),
            ]
            shown_cmd = [
                "docker",
                "build",
                *network_args,
                *target_args,
                *secret_args_shown,
                *proxy_args_shown,
                *recipe_args,
                *toml_args,
                "-t",
                tag,
                str(ctx),
            ]
        print(f"[build-image] exec: {shlex.join(shown_cmd)}")
        if subprocess.run(build_cmd).returncode != 0:
            action = "docker buildx build --push" if args.push else "docker build"
            print(f"error: {action} failed for {tag}", file=sys.stderr)
            return 1

        if not args.push:
            print(f"[build-image] built local image {tag}")
            return 0

        try:
            digest_ref = f"{_repository(tag)}@{_digest_from_metadata(metadata_file)}"
        except ValueError as exc:
            print(
                f"error: pushed {tag} but {exc}; task.toml was not pinned",
                file=sys.stderr,
            )
            return 1

    print(f"[build-image] pushed {digest_ref}")
    if target_args:
        return 0
    task_toml = task_dir / "task.toml"
    if not _pin_docker_image(task_toml, digest_ref):
        print(
            f"error: could not write docker_image under [environment] "
            f"in {task_toml}; pin it "
            f"manually by adding this line to [environment]:\n"
            f'  docker_image = "{digest_ref}"',
            file=sys.stderr,
        )
        return 1
    return 0


# ---------------------------------------------------------------------------
# peek: one-screen status of a trial's running sandbox (or its host-side
# residue). One output for humans and the dev agent skill alike: agent-output
# tail, loop-test submit history, resume markers, snapshot listing.
# ---------------------------------------------------------------------------

_PEEK_TAIL = 15

# Everything worth seeing live inside the sandbox, in one exec. Paths are the
# co-resident conventions (/logs/agent, /var/log/loop-test.log, TASK_SNAPSHOT_DIR);
# each section degrades to a placeholder when its file is absent.
_PEEK_EXEC_SCRIPT = f"""\
echo '-- /logs/agent (newest file, tail) --'
f=$(ls -tp /logs/agent 2>/dev/null | grep -v '/$' | head -n 1)
if [ -n "$f" ]; then tail -n {_PEEK_TAIL} "/logs/agent/$f"; else echo '(none)'; fi
echo; echo '-- loop-test submits (/var/log/loop-test.log) --'
s=$(grep -a 'submit' /var/log/loop-test.log 2>/dev/null | tail -n 8)
if [ -n "$s" ]; then echo "$s"; else echo '(none)'; fi
echo; echo '-- resume history (/logs/agent/task-resume.log) --'
if [ -s /logs/agent/task-resume.log ]; then tail -n 5 /logs/agent/task-resume.log; else echo '(none)'; fi
echo; echo '-- snapshots --'
ls -l "${{TASK_SNAPSHOT_DIR:-/var/lib/task/snapshots}}" 2>/dev/null || echo '(none)'
"""


def _is_trial_dir(path: Path) -> bool:
    """A trial dir carries a config.json with a top-level trial_name (a job
    dir's config.json has none)."""
    cfg = path / "config.json"
    if not cfg.is_file():
        return False
    try:
        return "trial_name" in json.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False


def _peek_trial_dirs(path: Path) -> list[Path]:
    if _is_trial_dir(path):
        return [path]
    if path.is_dir():
        return sorted(p for p in path.iterdir() if _is_trial_dir(p))
    return []


def _tail_lines(path: Path, n: int) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except OSError:
        return []


def _sanitize_compose_name(name: str) -> str:
    """Mirror harbor's docker compose project-name sanitizer, which turns the
    trial name into the container-name prefix (<project>-main-1)."""
    name = name.lower()
    if not re.match(r"^[a-z0-9]", name):
        name = "0" + name
    return re.sub(r"[^a-z0-9_-]", "-", name)


def _find_docker_container(trial_name: str) -> str | None:
    if shutil.which("docker") is None:
        return None
    try:
        out = subprocess.run(
            ["docker", "ps", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    needle = _sanitize_compose_name(trial_name)
    for name in out.split():
        # Compose names containers <project>-<service>-<index>; anchor on the
        # full project prefix so trials whose names prefix each other cannot
        # match the wrong container.
        if name.startswith(needle + "-"):
            return name
    return None


def _print_docker_peek(container: str) -> None:
    print(f"container: {container} (running)")
    try:
        proc = subprocess.run(
            ["docker", "exec", container, "sh", "-c", _PEEK_EXEC_SCRIPT],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"docker exec failed: {exc}")
        return
    print(proc.stdout.rstrip() or proc.stderr.rstrip())


def _print_host_peek(trial_dir: Path) -> None:
    """Degraded view from whatever harbor already synced to the host trial dir."""
    agent_dir = trial_dir / "agent"
    files = (
        [p for p in agent_dir.iterdir() if p.is_file() and p.name != "task-resume.log"]
        if agent_dir.is_dir()
        else []
    )
    print(f"-- host {trial_dir.name}/agent (newest file, tail) --")
    if files:
        newest = max(files, key=lambda p: p.stat().st_mtime)
        print(f"[{newest.name}]")
        print("\n".join(_tail_lines(newest, _PEEK_TAIL)) or "(empty)")
    else:
        print("(none synced)")
    resume = agent_dir / "task-resume.log"
    if resume.is_file():
        print("-- resume history --")
        print("\n".join(_tail_lines(resume, 5)))
    reward = trial_dir / "verifier" / "reward.json"
    if reward.is_file():
        print(
            f"-- verifier/reward.json --\n{reward.read_text(encoding='utf-8').strip()}"
        )


def _peek_one(trial_dir: Path) -> None:
    cfg = json.loads((trial_dir / "config.json").read_text(encoding="utf-8"))
    trial_name = cfg["trial_name"]
    env_type = cfg.get("environment", {}).get("type", "?")
    done = (trial_dir / "result.json").is_file()
    print(
        f"=== {trial_name} [{env_type}] "
        f"{'finished (result.json present)' if done else 'no result.json — running or aborted'} ==="
    )

    if env_type == "docker":
        container = _find_docker_container(trial_name)
        if container:
            _print_docker_peek(container)
            return
        print("no running container found; showing host-side synced files")
    elif env_type == "modal":
        # No cheap host-side handle to the sandbox: harbor keeps the sandbox id
        # in memory only, but labels the sandbox harbor.session_id=<trial_name>.
        print(
            "modal backend: cannot exec into the sandbox from here; "
            "try `modal container list` (labeled harbor.session_id="
            f"{trial_name}), then `modal shell <sandbox-id>`. "
            "Showing host-side synced files"
        )
    _print_host_peek(trial_dir)


def _cmd_peek(args: argparse.Namespace) -> int:
    trials = _peek_trial_dirs(Path(args.path))
    if not trials:
        print(
            f"error: {args.path} is neither a trial dir nor a job dir "
            f"containing trial dirs",
            file=sys.stderr,
        )
        return 2
    for trial_dir in trials:
        _peek_one(trial_dir)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="climb",
        description="The Climb benchmark tooling: task validation, LADDER "
        "aggregation, task image builds, and trial sandbox peeking.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    v = sub.add_parser(
        "validate",
        help="statically validate task directories "
        "against the task spec",
    )
    v.add_argument(
        "paths", nargs="+", help="task dir(s), or a directory containing task dirs"
    )
    v.set_defaults(func=_cmd_validate)

    a = sub.add_parser(
        "aggregate", help="roll Harbor jobs/ reward.json files into LADDER metrics"
    )
    a.add_argument("jobs_dir", help="a Harbor jobs/ tree (Search-Off run)")
    a.add_argument(
        "--search-on",
        metavar="JOBS_DIR",
        default=None,
        help="a second jobs/ tree (Search-On run); prints Search Lift",
    )
    a.add_argument("--json", action="store_true", help="emit JSON")
    a.add_argument("--clear-version", default="legacy",
                   help="legacy jobs, or the exact policy version of a clear-results JSON export")
    a.add_argument("--cohort-id", default=None,
                   help="require this cohort identity when selecting a versioned export")
    a.set_defaults(func=_cmd_aggregate)

    clear_export = sub.add_parser(
        "export-clear-results",
        help="derive a versioned clear-results JSON from an immutable receipt manifest",
    )
    clear_export.add_argument("manifest", help="climb.clear-inputs/v1 receipt manifest")
    clear_export.add_argument("output", help="new JSON file outside the source input directories")
    clear_export.add_argument("--clear-version", required=True,
                              help="exact installed policy version selected for this export")
    clear_export.add_argument("--policy-sha256", default=None,
                              help="require this policy digest; default: the installed policy digest")
    clear_export.set_defaults(func=_cmd_export_clear_results)

    task_export = sub.add_parser(
        "export-task", help="prepare a self-contained strict-clear task for native Harbor",
    )
    task_export.add_argument("path", help="source task or directory containing registered tasks")
    task_export.add_argument("output", help="new release root with tasks/ and shared build runtime")
    task_export.add_argument("--clear-version", required=True,
                             help="exact installed clear policy version for the native task")
    task_export.set_defaults(func=_cmd_export_task)

    evidence = sub.add_parser(
        "stage-evidence", help="verify and materialize a task's selected private archive objects",
    )
    evidence.add_argument("path", help="task directory containing its pinned evidence manifest")
    evidence.add_argument("output", help="destination for the manifest's install paths")
    evidence.add_argument("--manifest", default=None,
                          help="explicit repository maintenance manifest; default: task runtime manifest")
    evidence.add_argument("--secret", action="append", default=[],
                          help="hf_token source: id=hf_token,src=<file> or id=hf_token,env=<variable>")
    evidence.set_defaults(func=_cmd_stage_evidence)

    b = sub.add_parser(
        "build-image",
        help="assemble a task's docker build context (environment/ + _task/) "
        "and build (and optionally push + pin) a task's agent image",
        description="Stage the task's environment/ plus infra/coresident/ and "
        "the task's tests/ as _task/{coresident,grader} in a temp "
        "build context. By default run `docker build`; with --push, "
        "run `docker buildx build --push`. When --target is omitted, "
        "pin the registry digest into task.toml [environment].docker_image.",
    )
    b.add_argument(
        "path", help="task directory (must contain task.toml, environment/, tests/)"
    )
    b.add_argument(
        "--tag",
        default=None,
        help=f"image tag (default: {IMAGE_NAMESPACE}/<task-name>:dev)",
    )
    b.add_argument(
        "--push",
        action="store_true",
        help="build and push directly with buildx; when --target is omitted, "
        "pin the registry digest into task.toml's docker_image",
    )
    b.add_argument(
        "--network",
        default=None,
        help="network mode forwarded to docker build/buildx (for example: host)",
    )
    b.add_argument(
        "--target", default=None,
        help="named Dockerfile preview stage; --push prints its digest and preserves the task pin",
    )
    b.add_argument(
        "--build-arg", action="append", default=[],
        help="non-secret Dockerfile build argument (repeatable, NAME=VALUE)",
    )
    b.add_argument(
        "--secret",
        action="append",
        default=[],
        help="BuildKit secret specification; hf_token also authenticates host archive staging "
        "(repeatable; for example: id=hf_token,env=HF_TOKEN)",
    )
    b.set_defaults(func=_cmd_build_image)

    p = sub.add_parser(
        "peek",
        help="one-screen status of a trial's running sandbox (agent tail, "
        "loop-test submits, resume + snapshot state)",
        description="Locate the trial's RUNNING sandbox and print a short "
        "status summary. Local docker: exec into the matching "
        "container. Modal: prints how to reach the sandbox via "
        "the modal CLI. Without a reachable sandbox, falls back "
        "to the files harbor already synced to the trial dir.",
    )
    p.add_argument("path", help="a trial dir, or a job dir containing trial dirs")
    p.set_defaults(func=_cmd_peek)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
