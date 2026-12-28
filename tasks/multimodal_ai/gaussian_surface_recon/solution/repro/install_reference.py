#!/usr/bin/env python3
"""Install pinned reference dependencies and stage its source for oracle replay.

Run with the target venv's Python. The runtime.json beside a reference specifies
external source pins, package requirements and general pretrained resources.
Build products live in a temporary directory, outside the measured source tree.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib


def run(*command: str, cwd: Path | None = None) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def fetch_repo(path: Path, repository: dict) -> None:
    commit = repository['commit']
    if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
        raise ValueError('reference repositories require full immutable commit IDs')
    path.mkdir()
    run('git', 'init', '-q', str(path))
    run('git', '-C', str(path), 'fetch', '-q', '--depth', '1', repository['url'], commit)
    run('git', '-C', str(path), 'checkout', '-q', 'FETCH_HEAD')
    submodules = repository.get('submodules', [])
    if submodules:
        run('git', '-C', str(path), 'submodule', 'update', '--init', '--recursive', '--', *submodules)


def install_dependencies(reference: Path, target: Path) -> None:
    runtime = json.loads((reference / 'runtime.json').read_text())
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0')
    os.environ.setdefault('MAX_JOBS', '8')
    os.environ.update(HF_HUB_OFFLINE='0', TRANSFORMERS_OFFLINE='0')
    pip = ['uv', 'pip', 'install', '--python', sys.executable]
    with tempfile.TemporaryDirectory(prefix='gsr-reference-build-') as directory:
        build = Path(directory)
        # Keep the image's scientific/evaluator stack stable. Model libraries may
        # require a newer Hugging Face downloader than the data-build dependency.
        project = tomllib.loads((target / 'pyproject.toml').read_text())
        constraints = build / 'constraints.txt'
        constraints.write_text('\n'.join(req for req in project['project']['dependencies']
            if not req.lower().replace('_', '-').startswith('huggingface-hub')) + '\n')
        if runtime.get('packages'):
            run(*pip, '--constraint', str(constraints), *runtime['packages'])
        repositories = {}
        for name, repository in runtime['repositories'].items():
            repositories[name] = build / name
            fetch_repo(repositories[name], repository)
        for package in runtime.get('source_packages', []):
            run(*pip, '--no-deps', str(repositories[package['repository']] / package['path']))
        for extension in runtime['extensions']:
            path = repositories[extension['repository']] / extension['path']
            if 'rename' in extension:
                old, new = extension['rename']
                (path / old).rename(path / new)
                for source in [path / 'setup.py', *(path / new).rglob('*.py')]:
                    source.write_text(source.read_text().replace(old, new))
            run(*pip, '--no-deps', '--no-build-isolation', str(path))
        if runtime.get('weights'):
            from huggingface_hub import snapshot_download
            for weights in runtime['weights']:
                snapshot_download(weights['repository'], revision=weights['revision'],
                    local_dir=weights['path'], allow_patterns=weights['patterns'])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--target', type=Path, default=Path('/app'))
    parser.add_argument('--dependencies-only', action='store_true')
    args = parser.parse_args()
    os.umask(0o022)
    reference, target = args.reference.resolve(), args.target.resolve()
    if os.environ.get('TASK_SKIP_EXT_BUILD') != '1':
        install_dependencies(reference, target)
    if not args.dependencies_only:
        if (target / 'method').exists():
            shutil.rmtree(target / 'method')
        shutil.copytree(reference / 'method', target / 'method',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copy2(reference / 'config.yaml', target / 'config.yaml')


if __name__ == '__main__':
    main()
