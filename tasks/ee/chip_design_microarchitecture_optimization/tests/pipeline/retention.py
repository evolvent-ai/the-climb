"""Compact fixed NoC result directories after every native process is reaped.

The caller must own an exclusive workspace and confirm that its native groups
and shared-executor descendants have all stopped. This module does not inspect
receipts or establish that lifecycle condition. It only removes rebuildable
files in the system obj_dir and the five fixed physical pilot result trees.
Logs, reports, original case traces, captures, prepared inputs and bundles are
outside those scopes. Empty directories remain.
"""

from contextlib import ExitStack
from dataclasses import dataclass
import os
from pathlib import Path
import stat


_SYSTEM = Path("system/compile/output/obj_dir")
_PHYSICAL = Path("flow/output/results/asap7/floo_synth_nw_2tiles/pilot")
_ROOTS = (_SYSTEM, *(Path(f"physical_{i}") / _PHYSICAL for i in range(5)))
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@dataclass(frozen=True)
class _Entry:
    path: Path
    parent_fd: int
    info: os.stat_result
    link: str | None = None


def _signature(info: os.stat_result) -> tuple:
    identity = (info.st_dev, info.st_ino, info.st_mode)
    if stat.S_ISDIR(info.st_mode):
        return identity
    return (*identity, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _open_directory(parent_fd: int, path: Path, stack: ExitStack) -> tuple[int, _Entry] | None:
    try:
        info = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"Expected a real directory: {path}")
    fd = os.open(path.name, _DIRECTORY_FLAGS, dir_fd=parent_fd)
    stack.callback(os.close, fd)
    if _signature(os.fstat(fd)) != _signature(info):
        raise ValueError(f"Directory changed during retention planning: {path}")
    return fd, _Entry(path, parent_fd, info)


def _scan(fd: int, path: Path, stack: ExitStack) -> list[_Entry]:
    entries = []
    with os.scandir(fd) as children:
        names = sorted(child.name for child in children)
    for name in names:
        child = path / name
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            opened = _open_directory(fd, child, stack)
            if opened is None:
                raise ValueError(f"Directory disappeared during retention planning: {child}")
            child_fd, entry = opened
            entries.append(entry)
            entries.extend(_scan(child_fd, child, stack))
        elif stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
            link = os.readlink(name, dir_fd=fd) if stat.S_ISLNK(info.st_mode) else None
            entries.append(_Entry(child, fd, info, link))
        else:
            raise ValueError(f"Unsupported result entry: {child}")
    return entries


def _retained(root: Path, entries: list[_Entry], *, system: bool) -> set[Path]:
    inventory = {entry.path: entry for entry in entries}
    links = {}
    for entry in entries:
        if entry.link is None:
            continue
        target = Path(os.path.normpath(entry.path.parent / entry.link))
        if not target.is_relative_to(root):
            raise ValueError(f"Result symlink escapes its fixed tree: {entry.path}")
        if target == root or (target in inventory and stat.S_ISDIR(inventory[target].info.st_mode)):
            raise ValueError(f"Directory symlinks are not supported: {entry.path}")
        if target not in inventory:
            raise ValueError(f"Result symlink has an unavailable target: {entry.path}")
        links[entry.path] = target

    def closure(path: Path) -> set[Path]:
        chain = set()
        while True:
            if path in chain:
                raise ValueError(f"Result symlink cycle: {path}")
            chain.add(path)
            if path not in links:
                return chain
            path = links[path]

    # Validate every link without reading a target outside the inventory. This
    # also refuses directory, dangling and external links in disposable files.
    for path in links:
        closure(path)
    kept = set()
    for entry in entries:
        if stat.S_ISDIR(entry.info.st_mode):
            continue
        keep = (entry.path == root / "Vtb_gwaihir_top" if system else
                entry.path.name in {"1_synth.odb", "1_synth.sdc"}
                or entry.path.name.startswith("6_final."))
        if keep:
            kept.update(closure(entry.path))
    return kept


def _record(entry: _Entry, workspace: Path) -> dict:
    return {"path": entry.path.relative_to(workspace).as_posix(), "bytes": entry.info.st_size,
            "kind": "symlink" if entry.link is not None else "file"}


def compact_workspace(workspace: Path) -> dict:
    """Remove rebuildable files only after the caller has reaped every process.

    All six scopes, symlink closures and entry identities are checked before
    the first unlink. Traversal and unlink use directory fds with O_NOFOLLOW.
    A missing workspace or scope is harmless. Results may be partial or failed;
    their receipts and all paths outside the fixed scopes remain untouched.

    Retained/deleted lists cover files within those scopes, using relative paths
    and lstat sizes. Byte totals are logical sizes, including symlink text; they
    are not a measurement of reclaimed blocks or unique hard-linked storage.
    No file contents are read or hashed. Ordinary unlink I/O errors propagate.
    """
    workspace = workspace.absolute()
    if ".." in workspace.parts:
        raise ValueError("Workspace path must not contain '..'")
    retained = []
    deleted = []
    with ExitStack() as stack:
        fd = os.open(workspace.anchor, _DIRECTORY_FLAGS)
        stack.callback(os.close, fd)
        entries = []
        path = Path(workspace.anchor)
        for part in workspace.parts[1:]:
            path /= part
            opened = _open_directory(fd, path, stack)
            if opened is None:
                return {"retained": [], "deleted": [], "retained_bytes": 0, "deleted_bytes": 0}
            fd, entry = opened
            entries.append(entry)
        workspace_fd = fd
        for relative in _ROOTS:
            fd = workspace_fd
            root = workspace
            for part in relative.parts:
                root /= part
                opened = _open_directory(fd, root, stack)
                if opened is None:
                    break
                fd, entry = opened
                entries.append(entry)
            else:
                tree = _scan(fd, root, stack)
                entries.extend(tree)
                kept = _retained(root, tree, system=relative == _SYSTEM)
                for entry in tree:
                    if not stat.S_ISDIR(entry.info.st_mode):
                        (retained if entry.path in kept else deleted).append(entry)

        # Check the complete plan before changing any result tree. Unlink is
        # anchored to opened parent directories, never a followed path string.
        for entry in entries:
            current = os.stat(entry.path.name, dir_fd=entry.parent_fd, follow_symlinks=False)
            if (_signature(current) != _signature(entry.info)
                    or (entry.link is not None
                        and os.readlink(entry.path.name, dir_fd=entry.parent_fd) != entry.link)):
                raise ValueError(f"Entry changed during retention planning: {entry.path}")
        retained.sort(key=lambda entry: entry.path)
        deleted.sort(key=lambda entry: entry.path)
        report = {"retained": [_record(entry, workspace) for entry in retained],
                  "deleted": [_record(entry, workspace) for entry in deleted],
                  "retained_bytes": sum(entry.info.st_size for entry in retained),
                  "deleted_bytes": sum(entry.info.st_size for entry in deleted)}
        for entry in deleted:
            os.unlink(entry.path.name, dir_fd=entry.parent_fd)
        return report
