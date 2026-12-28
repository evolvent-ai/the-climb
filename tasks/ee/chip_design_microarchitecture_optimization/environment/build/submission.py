"""Capture the declared router implementation and restore its fixed context.

Only RTL is submitted. Tool recipes, tests, dependencies, packet types,
routing functions, system endpoints, and the two-router wrapper come from the
trusted baseline. The four implementation parameters in the synthesis package
are carried into both build frontends. New helper definitions may be included
from hw/include/floo_noc/user/*.svh (including subdirectories).

This module handles stable source capture and the public module declaration.
Protocol correctness still requires the original system regression. Compilation
and RTL execution must use the repository's shared candidate executor.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat

from implementation_config import configure_synth_package, parse_config
from rtl_snapshot import verify_snapshot
from rtl_language import validate_hardware_sources


EDITABLE_MODULES = (
    'floo_cut', 'floo_fifo', 'floo_vc_arbiter', 'floo_wormhole_arbiter',
    'floo_output_arbiter', 'floo_router', 'floo_nw_router',
    'floo_reduction_arbiter', 'floo_reduction_sync', 'floo_reduction_unit',
)
PARAMETERS = 'hw/synth/floo_synth_params_pkg.sv'
HELPERS = 'hw/include/floo_noc/user'
MAX_SOURCE_BYTES = 16 * 1024**2
MAX_FILE_BYTES = 4 * 1024**2
MAX_FILES = 1024
MAX_DIRECTORIES = 128
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def signature(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _open_directory_component(name: str | Path, *, dir_fd: int | None = None) -> int:
    """Bind a real directory entry to the descriptor used for source capture."""
    before = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    if not stat.S_ISDIR(before.st_mode):
        raise OSError(f'Expected a real source directory: {name}')
    fd = os.open(name, DIRECTORY_FLAGS, dir_fd=dir_fd)
    try:
        opened = os.fstat(fd)
        after = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        expected = before.st_dev, before.st_ino
        if any(not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != expected
               for info in (opened, after)):
            raise OSError('Source directory changed while opening')
        return fd
    except BaseException:
        os.close(fd)
        raise


def open_root(path: Path) -> int:
    """Open every ancestor without following candidate-controlled links."""
    absolute = Path(os.path.abspath(path))
    # Directory O_NOFOLLOW behavior differs across runtimes; bind the entry too.
    fd = _open_directory_component(absolute.anchor)
    try:
        for component in absolute.parts[1:]:
            child = _open_directory_component(component, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def open_relative(root_fd: int, relative: str, *, directory: bool = False) -> int:
    parts = Path(relative).parts
    if not parts or Path(relative).is_absolute() or any(p in ('.', '..') for p in parts):
        raise ValueError('Invalid source path')
    fd = os.dup(root_fd)
    try:
        for component in parts[:-1]:
            child = _open_directory_component(component, dir_fd=fd)
            os.close(fd)
            fd = child
        if directory:
            return _open_directory_component(parts[-1], dir_fd=fd)
        return os.open(parts[-1], FILE_FLAGS, dir_fd=fd)
    finally:
        os.close(fd)


def helper_files(root_fd: int) -> list[str]:
    try:
        fd = open_relative(root_fd, HELPERS, directory=True)
    except FileNotFoundError:
        return []
    files = []
    directory_count = 0

    def visit(directory_fd: int, parent: str) -> None:
        nonlocal directory_count
        directory_count += 1
        if directory_count > MAX_DIRECTORIES or len(Path(parent).parts) > 12:
            raise ValueError('Helper directory limit exceeded')
        for name in sorted(os.listdir(directory_fd)):
            info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            relative = parent + '/' + name
            if stat.S_ISDIR(info.st_mode) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name):
                child = _open_directory_component(name, dir_fd=directory_fd)
                try:
                    visit(child, relative)
                finally:
                    os.close(child)
            elif stat.S_ISREG(info.st_mode) and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*\.svh', name):
                files.append(relative)
                if len(files) > MAX_FILES - len(EDITABLE_MODULES) - 1:
                    raise ValueError('Source file limit exceeded')
            else:
                raise ValueError(f'Expected a regular helper header or directory: {relative}')
    try:
        visit(fd, HELPERS)
    finally:
        os.close(fd)
    return files


def read_submission(root: Path) -> dict[str, bytes]:
    fd = open_root(root)
    try:
        helpers = helper_files(fd)
        paths = [*(f'hw/{name}.sv' for name in EDITABLE_MODULES), PARAMETERS, *helpers]
        before = {}
        for path in paths:
            source = open_relative(fd, path)
            try:
                info = os.fstat(source)
                if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_FILE_BYTES:
                    raise ValueError(f'Invalid source type or size: {path}')
                before[path] = signature(info)
            finally:
                os.close(source)
        if sum(value[3] for value in before.values()) > MAX_SOURCE_BYTES:
            raise ValueError('Source byte limit exceeded')
        result = {}
        for path, expected in before.items():
            with os.fdopen(open_relative(fd, path), 'rb') as source:
                if signature(os.fstat(source.fileno())) != expected:
                    raise ValueError(f'Source changed before capture: {path}')
                raw = source.read(MAX_FILE_BYTES + 1)
                if len(raw) != expected[3] or signature(os.fstat(source.fileno())) != expected:
                    raise ValueError(f'Source changed during capture: {path}')
            raw.decode('utf-8')
            result[path] = raw
        if helper_files(fd) != helpers:
            raise ValueError('Helper inventory changed during capture')
        for path, expected in before.items():
            source = open_relative(fd, path)
            try:
                if signature(os.fstat(source)) != expected:
                    raise ValueError(f'Source changed after capture: {path}')
            finally:
                os.close(source)
        return result
    finally:
        os.close(fd)


def module_header(text: str) -> str:
    # This is the fixed author's literal header, not an SV semantic parser.
    # Ignore comments/whitespace while retaining every declaration token.
    text = re.sub(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"', ' ', text)
    starts = list(re.finditer(r'\bmodule\s+floo_nw_router\b', text))
    if len(starts) != 1:
        raise ValueError('Expected one floo_nw_router declaration')
    end = text.find(');', starts[0].end())
    if end < 0:
        raise ValueError('Incomplete floo_nw_router declaration')
    header = text[starts[0].start():end + 2]
    return ' '.join(re.findall(r'[A-Za-z_$][A-Za-z0-9_$]*|[0-9]+|[^\s]', header))


def capture(source: Path, baseline: Path, target: Path) -> dict:
    """Create a fresh immutable snapshot; never import or execute submitted code."""
    verify_snapshot(baseline)
    baseline_record = json.loads((baseline / 'rtl_identity.json').read_text())
    submitted = read_submission(source)
    implementation = parse_config(submitted[PARAMETERS].decode())
    helper_paths = {path.removeprefix('hw/include/') for path in submitted if path.startswith(HELPERS + '/')}
    # Only include names already used by the fixed author modules are trusted.
    # Their bytes and transitive dependencies come from the pinned build context.
    trusted_includes = set()
    for name in EDITABLE_MODULES:
        text = (baseline / f'hw/{name}.sv').read_text()
        trusted_includes.update(re.findall(r'^\s*`include\s+"([^"\n]+)"', text, re.M))
    validate_hardware_sources(
        [raw.decode() for path, raw in submitted.items() if path != PARAMETERS],
        helper_paths=helper_paths, trusted_includes=trusted_includes,
        editable_modules=set(EDITABLE_MODULES))
    public_module = 'hw/floo_nw_router.sv'
    if module_header(submitted[public_module].decode()) != module_header((baseline / public_module).read_text()):
        raise ValueError('The public router declaration changed')
    # Restore the entire package except the four declared implementation values.
    submitted[PARAMETERS] = configure_synth_package(
        (baseline / PARAMETERS).read_text(), implementation).encode()
    target = target.absolute()
    target.mkdir(parents=True, exist_ok=False)
    try:
        files = {}
        for relative in sorted(set(baseline_record['files']) | set(submitted)):
            raw = submitted.get(relative)
            if raw is None:
                raw = (baseline / relative).read_bytes()
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            path.chmod(0o444)
            files[relative] = hashlib.sha256(raw).hexdigest()
        verify_snapshot(baseline)
        digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        record = {'format': 1, 'purpose': 'captured candidate RTL', 'files': files,
                  'rtl_sha256': digest, 'source': str(source.absolute()),
                  'source_boundary': 'router-implementation-v1',
                  'baseline_sha256': baseline_record['rtl_sha256'],
                  'implementation_config': asdict(implementation),
                  'candidate_boundary_validated': False,
                  'validation_scope': 'stable source capture, fixed context, public declaration and lexical hardware guard; behavior and complete execution still required'}
        (target / 'rtl_identity.json').write_text(json.dumps(record, indent=2) + '\n')
        (target / 'rtl_identity.json').chmod(0o444)
        for directory in sorted((p for p in target.rglob('*') if p.is_dir()), reverse=True):
            directory.chmod(0o555)
        target.chmod(0o555)
        return record
    except BaseException:
        # All directories remain writable until the final successful seal.
        shutil.rmtree(target)
        raise


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description='Capture the same router-source boundary used by grading')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True,
                        help='Installed immutable Multiplane baseline snapshot')
    parser.add_argument('--output', type=Path, required=True, help='Fresh capture directory')
    args = parser.parse_args()
    record = capture(args.source, args.baseline, args.output)
    print(json.dumps({'rtl_sha256': record['rtl_sha256'], 'files': len(record['files']),
                      'output': str(args.output.absolute()),
                      'implementation_config': record['implementation_config']}))


if __name__ == '__main__':
    main()
