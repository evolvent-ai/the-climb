"""Restore the fixed public files over /app, then gate the submitted source.

Shared mode runs the verifier in the agent's own container against /app as-is;
there is no separate "submission copy". The prep is:

  1. restore the fixed public interface.py (the single fixed file: entrypoint,
     ABCs and validity gate in one module) from the pristine tests/_handout/
     copy, so the agent cannot rewrite how scoring invokes its code;
  2. the source gate: generator.py present, within the source-size cap, and
     py_compile-clean (train.py too, when present);
  3. a STATIC import check on the submitted modules (generator.py, train.py and
     any /app-local modules they import): the frozen MLIP relaxer force fields
     and the scoring stack are the JUDGE and must never be imported by scored
     code. This is a static analysis of the submitted source only — nothing is
    executed here, and there is no runtime hook. Grader framework source,
    weights and hidden reference bytes are absent from the agent sandbox; some
    shared scientific package code (including the MatterSim package without its
    grader weights) may exist in the frozen environment and is still forbidden
    to submitted source by this gate.

Every check is fail-closed: the caller turns a non-empty error string into
correctness 0 / reward 0.
"""
from __future__ import annotations

import ast
import json
import os
import py_compile
import shutil
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.9 fallback
    tomllib = None
    try:
        import toml
    except ModuleNotFoundError:
        toml = None

DEFAULT_FIXED_FILES = ["interface.py"]

# Source-size cap on the submitted generator (bytes) — carried from the
# pre-v3.1 grader unchanged.
GENERATOR_MAX_BYTES = 262144

# The final re-run stages a fresh, TEXT-ONLY source tree. This is deliberately
# narrower than the artifact collector: shipped model/checkpoint/cache bytes
# never become inputs to train.py, even though shared-mode verification runs in
# the same outer container after the agent exits.
SOURCE_TOTAL_MAX_BYTES = 4 * 1024 * 1024
SOURCE_FILE_MAX_BYTES = 512 * 1024
SOURCE_SUFFIX_ALLOWLIST = {
    ".py", ".yaml", ".yml", ".json", ".toml", ".txt", ".md",
    ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".sh",
}
SOURCE_BASENAME_ALLOWLIST = {"config.yaml", "pyproject.toml"}
SOURCE_SKIP_ANYWHERE_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".cache",
}
SOURCE_SKIP_TOP_LEVEL_DIRS = {
    "data", "model", "models", "ckpt", "checkpoint", "checkpoints",
    "outputs", "cache",
}

# Modules the submitted source must not import, carried VERBATIM from the old
# grader's static scan. These are the JUDGE: the MLIP relaxer the verifier uses
# to score, plus other force fields that could relax or property-rank final
# candidates. Importing them would violate the direct-sample contract and could
# game S.U.N._MLFF or the RMSD gate. Generative-method imports are not banned by
# this list; the release task simply does not ship MatterGen or another complete
# generative framework into the agent namespace. Owner-frozen L2/L3 may use
# their own pinned framework during external reproduction.
_BLOCKED_TOP_LEVEL = {"mattersim", "chgnet", "mace", "matgl"}
_BLOCKED_DOTTED = {"mattergen.evaluation", "crystaldiff.evaluation"}

# Bound on the transitive /app-local module walk (defensive; a submission has
# no legitimate reason to approach this).
_MAX_SCANNED_FILES = 200


class SubmissionError(ValueError):
    """An invalid candidate source tree, rather than a broken grader asset."""


# --- fixed-file restore (model_merge pattern) -------------------------------

def _fixed_files(tests_dir: str | None = None) -> list[str]:
    raw = os.environ.get("FIXED_FILES_JSON") if os.environ.get("TASK_INTERNAL_FIXED_FILES_JSON") == "1" else None
    if raw is not None:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = []
        fixed = [str(x) for x in data if isinstance(x, str)]
        if fixed:
            return fixed
    if tests_dir:
        manifest = Path(tests_dir).resolve() / "_handout" / "fixed_files.json"
        if manifest.is_file():
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                fixed = [str(x) for x in data if isinstance(x, str)]
                if fixed:
                    return fixed
            except (OSError, json.JSONDecodeError):
                pass
    task_toml = Path(__file__).resolve().parents[2] / "task.toml"
    if task_toml.is_file():
        try:
            if tomllib is not None:
                with task_toml.open("rb") as f:
                    data = tomllib.load(f)
            elif toml is not None:
                data = toml.loads(task_toml.read_text(encoding="utf-8"))
            else:
                data = {}
            fixed = data.get("files", {}).get("fixed", [])
            if isinstance(fixed, list) and fixed:
                return [str(x) for x in fixed if isinstance(x, str)]
        except (OSError, AttributeError, ValueError):
            pass
    return list(DEFAULT_FIXED_FILES)


def _safe_rel(rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or not rel or rel.endswith("/"):
        raise ValueError(f"unsafe fixed file path: {rel!r}")
    return p


def _has_fixed_files(base: Path, fixed: list[str]) -> bool:
    return base.is_dir() and all((base / _safe_rel(rel)).is_file() for rel in fixed)


def default_handout_dir(tests_dir: str | None = None, fixed: list[str] | None = None) -> str:
    env = os.environ.get("HANDOUT_DIR") if os.environ.get("TASK_INTERNAL_HANDOUT_DIR") == "1" else None
    if env:
        return env
    fixed = fixed or []
    candidates: list[Path] = []
    if tests_dir:
        handout = Path(tests_dir).resolve() / "_handout"
        candidates.append(handout)
    candidates.append(Path("/handout"))
    if tests_dir:
        repo_env = Path(tests_dir).resolve().parent / "environment"
        candidates.append(repo_env)
    if fixed:
        for candidate in candidates:
            if _has_fixed_files(candidate, fixed):
                return str(candidate)
    for candidate in candidates:
        if candidate.is_dir():
            return str(candidate)
    return "/handout"


def restore_fixed_files(app_dir: str | None = None, tests_dir: str | None = None) -> str:
    """Restore each fixed public file from the handout over /app, in place.

    Returns the app dir. The fixed file at `app/rel` is removed without following
    symlinks first, so an agent-planted symlink can't redirect the write.
    """
    app = Path(app_dir or os.environ.get("APP_DIR", "/app")).resolve()
    fixed = _fixed_files(tests_dir)
    os.environ["FIXED_FILES_JSON"] = json.dumps(fixed)
    if not fixed:
        return str(app)

    handout = Path(default_handout_dir(tests_dir, fixed)).resolve()
    if not handout.is_dir():
        raise FileNotFoundError(f"HANDOUT_DIR not found: {handout}")
    if not app.is_dir():
        raise SubmissionError(f"submission source directory missing: {app}")

    for rel in fixed:
        safe = _safe_rel(rel)
        src = handout / safe
        if not src.is_file():
            raise FileNotFoundError(f"fixed file missing from handout: {rel}")
        # Recreate every parent below /app without following an agent-planted
        # symlink. Checking only the final file is insufficient for a nested
        # fixed path whose parent directory is itself a symlink.
        parent = app
        for part in safe.parts[:-1]:
            parent = parent / part
            if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                if parent.is_dir() and not parent.is_symlink():
                    shutil.rmtree(parent)
                else:
                    os.unlink(parent)
            parent.mkdir(mode=0o755, exist_ok=True)
        dst = app / safe
        # Remove any existing dst without following symlinks: a planted symlink
        # at the fixed-file path must not redirect the copy elsewhere.
        if dst.is_dir() and not dst.is_symlink():
            raise SubmissionError(f"fixed file replaced by a directory: {rel}")
        if dst.is_symlink() or dst.exists():
            os.unlink(dst)
        shutil.copy2(src, dst)
    return str(app)


def stage_clean_source(
    app_dir: str,
    out_dir: str,
    *,
    fixed_source_dir: "str | None" = None,
) -> str:
    """Copy an allowlisted text-only submission tree into ``out_dir``.

    Symlinks, device files, checkpoints, archives, NumPy/pickle payloads and
    hidden data directories are never followed or copied. The staged tree is
    the *only* cwd/PYTHONPATH used by the final train/generate subprocesses.
    Fixed files must already have been restored in ``app_dir``.

    Returns the absolute staged path. Raises on an unsafe/oversized tree so the
    verifier can fail closed.
    """
    src = Path(app_dir).resolve()
    dst = Path(out_dir).resolve()
    if not src.is_dir():
        raise SubmissionError(f"submission source directory missing: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, mode=0o755)

    total = 0
    copied: set[str] = set()
    for root, dirs, files in os.walk(src, topdown=True, followlinks=False):
        root_p = Path(root)
        # Never descend through a symlink, an ephemeral directory, or a
        # top-level artifact/data directory. Nested scientific source packages
        # named ``data`` or ``models`` remain legal.
        kept_dirs = []
        for name in sorted(dirs):
            p = root_p / name
            if (
                name in SOURCE_SKIP_ANYWHERE_DIRS
                or name.startswith(".")
                or (root_p == src and name in SOURCE_SKIP_TOP_LEVEL_DIRS)
            ):
                continue
            if p.is_symlink():
                raise SubmissionError(f"symlinked source directory is forbidden: {p.relative_to(src)}")
            kept_dirs.append(name)
        dirs[:] = kept_dirs

        for name in sorted(files):
            p = root_p / name
            rel = p.relative_to(src)
            parents = rel.parts[:-1]
            if (
                any(
                    part in SOURCE_SKIP_ANYWHERE_DIRS or part.startswith(".")
                    for part in parents
                )
                or (
                    parents
                    and parents[0] in SOURCE_SKIP_TOP_LEVEL_DIRS
                )
            ):
                continue
            if p.is_symlink():
                raise SubmissionError(f"symlinked source file is forbidden: {rel}")
            if not p.is_file():
                raise SubmissionError(f"non-regular source entry is forbidden: {rel}")
            suffix = p.suffix.lower()
            if suffix not in SOURCE_SUFFIX_ALLOWLIST and name not in SOURCE_BASENAME_ALLOWLIST:
                continue
            file_stat = p.stat()
            if file_stat.st_nlink != 1:
                raise SubmissionError(f"hard-linked source file is forbidden: {rel}")
            size = file_stat.st_size
            limit = GENERATOR_MAX_BYTES if rel.as_posix() == "generator.py" else SOURCE_FILE_MAX_BYTES
            if size > limit:
                raise SubmissionError(f"source file too large for clean staging: {rel} ({size} > {limit})")
            total += size
            if total > SOURCE_TOTAL_MAX_BYTES:
                raise SubmissionError(
                    f"text source tree exceeds {SOURCE_TOTAL_MAX_BYTES} bytes; "
                    "checkpoints/data must be produced by clean training"
                )
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
            os.chmod(target, 0o644)
            copied.add(rel.as_posix())

    if fixed_source_dir is not None:
        fixed_root = Path(fixed_source_dir).resolve()
        for relative in DEFAULT_FIXED_FILES:
            safe = _safe_rel(relative)
            source = fixed_root / safe
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"owner fixed source missing/unsafe: {source}")
            target = dst / safe
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            os.chmod(target, 0o644)
            copied.add(safe.as_posix())

    required = {"interface.py", "generator.py", "train.py"}
    missing = sorted(required - copied)
    if missing:
        raise SubmissionError(f"clean source staging missing required files: {missing}")
    for root, dirs, _files in os.walk(dst):
        os.chmod(root, 0o755)
        for name in dirs:
            os.chmod(os.path.join(root, name), 0o755)
    return str(dst)


# --- static import check (banned-module list carried from the old grader) ---

def _banned_name(name: str) -> bool:
    top = name.split(".")[0]
    if top in _BLOCKED_TOP_LEVEL:
        return True
    return any(name == d or name.startswith(d + ".") for d in _BLOCKED_DOTTED)


class _EscapingLocalModule(Exception):
    """A module file under /app is a symlink resolving OUTSIDE /app: the
    runtime import would follow it, but its content cannot be scanned in
    place. Fail closed — banned imports can't be ruled out."""


def _local_candidates(app: Path, dotted: str) -> list[Path]:
    """Resolve a dotted module name to the /app-local files that would satisfy
    the import (top-level package/module plus the fully dotted submodule).
    A candidate that EXISTS under /app but resolves outside it (an escaping
    symlink) raises _EscapingLocalModule instead of being silently skipped."""
    out: list[Path] = []
    parts = [p for p in dotted.split(".") if p]
    if not parts:
        return out
    prefixes = [parts[:1]]
    if len(parts) > 1:
        prefixes.append(parts)
    for prefix in prefixes:
        base = app.joinpath(*prefix)
        for cand in (base.with_suffix(".py"), base / "__init__.py"):
            try:
                if not cand.is_file():
                    continue
                resolved = cand.resolve()
                if resolved.is_relative_to(app):
                    out.append(resolved)
                else:
                    raise _EscapingLocalModule(
                        f"{cand.relative_to(app)} resolves outside /app "
                        f"(escaping symlink) — cannot scan, failing closed")
            except (OSError, ValueError):
                continue
    return out


def _scan_file(app: Path, path: Path) -> tuple[str, list[Path]]:
    """Return (error, next_local_files). Non-empty error => banned import or an
    unparseable local module (fail-closed: banned imports can't be ruled out)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError as exc:
        return f"cannot parse {path.name} for the import check: {exc}", []
    nxt: list[Path] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _banned_name(alias.name):
                    return f"banned import in {path.name}: {alias.name}", []
                nxt.extend(_local_candidates(app, alias.name))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 0:
                if mod and _banned_name(mod):
                    return f"banned import in {path.name}: from {mod}", []
                if mod:
                    nxt.extend(_local_candidates(app, mod))
                # `from <pkg> import <name>` can bind a SUBMODULE: check and
                # enqueue every `<pkg>.<name>` too (mirrors the relative branch;
                # also catches e.g. `from mattergen import evaluation`, where
                # only the package name is not itself banned).
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    sub = ".".join([p for p in [mod, alias.name] if p])
                    if sub and _banned_name(sub):
                        return (f"banned import in {path.name}: "
                                f"from {mod or alias.name} import {alias.name}"), []
                    if sub:
                        nxt.extend(_local_candidates(app, sub))
            else:
                # Relative import: resolve against the importing file's package.
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                try:
                    rel = base.resolve().relative_to(app)
                except (OSError, ValueError):
                    continue
                dotted = ".".join(list(rel.parts) + ([mod] if mod else []))
                if dotted and _banned_name(dotted):
                    return f"banned import in {path.name}: from {'.' * node.level}{mod}", []
                if dotted:
                    nxt.extend(_local_candidates(app, dotted))
                for alias in node.names:
                    sub = ".".join([p for p in [dotted, alias.name] if p])
                    if sub:
                        nxt.extend(_local_candidates(app, sub))
    return "", nxt


def scan_banned_imports(app_dir: str) -> str:
    """Static, transitive import check over generator.py, train.py and every
    /app-local module they import. Returns "" when clean, else the violation.
    Fail-closed: an unresolvable/unparseable local module is an error too."""
    app = Path(app_dir).resolve()
    queue: list[Path] = []
    for name in ("generator.py", "train.py"):
        p = app / name
        if p.is_file():
            queue.append(p.resolve())
    seen: set[Path] = set()
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        if len(seen) > _MAX_SCANNED_FILES:
            return f"import check aborted: more than {_MAX_SCANNED_FILES} local modules"
        try:
            err, nxt = _scan_file(app, path)
        except _EscapingLocalModule as exc:
            return f"import check failed closed: {exc}"
        if err:
            return err
        queue.extend(n for n in nxt if n not in seen)
    return ""


# --- submitted-source gate ---------------------------------------------------

def check_submission(app_dir: str) -> str:
    """Source gate on the restored /app. Returns "" when the submission may be
    re-run, else a human-readable error (caller fail-closes to reward 0)."""
    gen_path = os.path.join(app_dir, "generator.py")
    if not os.path.isfile(gen_path):
        return f"generator.py missing at {gen_path}"
    size = os.path.getsize(gen_path)
    if size > GENERATOR_MAX_BYTES:
        return f"generator.py too large ({size} B > {GENERATOR_MAX_BYTES} B)"
    try:
        py_compile.compile(gen_path, doraise=True)
    except py_compile.PyCompileError as exc:
        return f"generator.py does not py_compile: {exc}"
    train_path = os.path.join(app_dir, "train.py")
    if os.path.isfile(train_path):
        try:
            py_compile.compile(train_path, doraise=True)
        except py_compile.PyCompileError as exc:
            return f"train.py does not py_compile: {exc}"
    return scan_banned_imports(app_dir)
