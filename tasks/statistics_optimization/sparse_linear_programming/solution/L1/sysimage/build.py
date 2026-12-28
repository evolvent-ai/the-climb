#!/usr/bin/env python3
"""Build a source-bound generic Julia sysimage on a CUDA worker; verify its ABI."""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
from pathlib import Path
import shutil
import subprocess
import sys
import time


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(reference: Path, output: Path) -> dict:
    recipe = Path(__file__).parent
    output.mkdir(parents=True, exist_ok=True)
    adapter = reference / 'TaskReference'
    compiler = reference / 'compiler-project'
    adapter.mkdir(exist_ok=True)
    (adapter / 'src').mkdir(exist_ok=True)
    compiler.mkdir(exist_ok=True)
    source = recipe.parent
    source_paths = [source / 'hpr_adapter.jl', *sorted((source / 'hpr_lp/src').rglob('*.jl'))]
    source_paths += [source / 'hpr_lp' / name for name in
                     ('Project.toml', 'Manifest.toml', 'LocalPreferences.toml')]
    source_files = {}
    for path in source_paths:
        relative = path.relative_to(source)
        target = reference / 'L1' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        source_files[relative.as_posix()] = sha256(target)
    for name in ('Project.toml', 'Manifest.toml', 'LocalPreferences.toml'):
        shutil.copyfile(recipe / ('TaskReference.' + name), adapter / name)
    for name in ('Project.toml', 'Manifest.toml'):
        shutil.copyfile(recipe / ('PackageCompiler.' + name), compiler / name)
    (adapter / 'src/TaskReference.jl').write_text(
        'module TaskReference\ninclude("/opt/task-reference/L1/hpr_adapter.jl")\nend\n')
    # The stable mount spelling must also appear in the Julia manifest paths.
    if str(reference) != '/opt/task-reference':
        raise ValueError('reference must use the immutable /opt/task-reference mount')
    subprocess.run(['julia', '--startup-file=no', '--project=' + str(compiler), '-e',
                    'using Pkg; Pkg.instantiate(); Pkg.precompile()'], check=True, timeout=900)

    sys.path.insert(0, '/opt/task-tools')
    from lp_cases import fresh_lp
    from lp_protocol import write_input
    from kkt_verifier import verify_kkt
    from run_candidate import run_candidate

    tiny, fingerprint = fresh_lp({'seed_hex': f'{140018:032x}', 'profile': 'block_angular',
                                  'rows': 32, 'columns': 48, 'target_nnz': 220})
    fixture = reference / 'public-precompile.bin'
    write_input(fixture, tiny, target=1e-8, wall_cap_seconds=180, algorithm_seed=749)
    precompile = reference / 'precompile.jl'
    precompile.write_text('using TaskReference\nTaskReference.main("/opt/task-reference/public-precompile.bin", "/tmp/task-precompile-output.bin")\n')
    started = time.monotonic()
    subprocess.run(['julia', '--startup-file=no', '--project=' + str(compiler), '-e',
        'using PackageCompiler; create_sysimage(["TaskReference"]; project="/opt/task-reference/TaskReference", '
        'sysimage_path="/opt/task-reference/hpr_sysimage.so", cpu_target="generic", '
        'precompile_execution_file="/opt/task-reference/precompile.jl")'], check=True, timeout=3600)
    elapsed = time.monotonic() - started
    for path in reference.rglob('*'):
        if path.is_symlink():
            continue
        mode = path.stat().st_mode & 0o777
        path.chmod(mode | (0o555 if path.is_dir() or mode & 0o111 else 0o444))
    wrapper = reference / 'hpr_candidate'
    wrapper.write_text('#!/bin/sh\nmkdir -p /tmp/task-julia-depot\n'
        'export JULIA_DEPOT_PATH=/tmp/task-julia-depot:/opt/task-reference/depot\n'
        'exec julia --startup-file=no -J /opt/task-reference/hpr_sysimage.so '
        '--project=/opt/task-reference/TaskReference -e '
        "'using TaskReference; TaskReference.main(ARGS[1], ARGS[2])' \"$@\"\n")
    wrapper.chmod(0o555)
    image = reference / 'hpr_sysimage.so'
    report = {'complete': False, 'scope': 'public_only_reference_precompilation',
              'cpu_target': 'generic', 'packagecompiler_version': '2.4.2',
              'sysimage_build_seconds': elapsed, 'system_image_sha256': sha256(image),
              'system_image_bytes': image.stat().st_size, 'public_instance_sha256': fingerprint,
              'adapter_sha256': sha256(reference / 'L1/hpr_adapter.jl'),
              'reference_source_files': source_files,
              'compiler_manifest_sha256': sha256(compiler / 'Manifest.toml'),
              'reference_manifest_sha256': sha256(adapter / 'Manifest.toml'), 'attempts': []}
    for repeat in range(2):
        result = run_candidate(wrapper, tiny, target=1e-8, wall_cap_seconds=90,
            algorithm_seed=749, candidate_exec_path=Path('/opt/task_infra/candidate_exec.py'),
            runtime_dir=reference, venv_dir=Path('/opt/task-runtime/venv'))
        if result.output is None or result.status != 'ok':
            raise RuntimeError('exact-namespace HPR sysimage failed: ' + result.status)
        certificate = verify_kkt(tiny.matrix, tiny.objective, tiny.constraint_lower,
            tiny.constraint_upper, tiny.variable_lower, tiny.variable_upper,
            result.output.primal, result.output.dual, result.output.reduced_cost)
        report['attempts'].append({'repeat': repeat, 'wall_seconds': result.elapsed_seconds,
                                  'kkt': certificate.to_dict()})
        if certificate.error > 1e-8:
            raise RuntimeError('HPR sysimage output failed the independent certificate')
    with image.open('rb') as source, lzma.open(output / 'hpr_sysimage.xz', 'wb', preset=3) as target:
        shutil.copyfileobj(source, target)
    for relative in ('TaskReference/Project.toml', 'TaskReference/Manifest.toml',
                     'TaskReference/LocalPreferences.toml', 'TaskReference/src/TaskReference.jl',
                     'compiler-project/Manifest.toml', 'hpr_candidate'):
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference / relative, destination)
    report.update(complete=True, compressed_sha256=sha256(output / 'hpr_sysimage.xz'))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=Path('/opt/task-reference'))
    parser.add_argument('--output', type=Path, default=Path('/opt/task-study'))
    args = parser.parse_args()
    report = {'complete': False, 'started_unix': time.time()}
    try:
        report.update(build(args.reference, args.output))
    except Exception as error:
        report.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        args.output.mkdir(parents=True, exist_ok=True)
        report['finished_unix'] = time.time()
        (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
