"""Install the current task over its unchanged, calibrated numerical runtime."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess

STAGE = Path('/tmp/task-overlay')
GRADER = Path('/opt/task_grader')
RUNTIME_SHA256 = '6cf8d4d02c785c4f497ae3638b4ef49d1d514dccf9ceb68388f06263ba9f7377'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_runtime(manifest: dict) -> None:
    for name, expected in manifest['files'].items():
        path = Path(name)
        if 'symlink' in expected:
            assert path.is_symlink() and os.readlink(path) == expected['symlink'], name
        else:
            info = path.lstat()
            assert stat.S_ISREG(info.st_mode) and info.st_size == expected['bytes'], name
            assert sha(path) == expected['sha256'], name


def copy(source: Path, destination: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, destination, symlinks=True, dirs_exist_ok=True)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def main() -> None:
    assert os.getuid() == os.geteuid() == 0
    runtime = Path('/opt/hc-runtime/runtime_manifest.json')
    assert sha(runtime) == RUNTIME_SHA256
    manifest = json.loads(runtime.read_bytes())
    check_runtime(manifest)
    assert sha(GRADER / 'ladder/calibration-v1/runtime_manifest.json') == RUNTIME_SHA256
    for program in ('bwrap', 'setpriv'):
        path = Path('/usr/bin') / program
        info = path.lstat()
        assert stat.S_ISREG(info.st_mode) and info.st_uid == 0
        assert info.st_mode & 0o111 and not info.st_mode & 0o6000
        assert sha(path) == manifest['files'][str(path)]['sha256']
        assert Path(shutil.which(program)).resolve() == path
    assert subprocess.check_output(['/usr/bin/bwrap', '--version'], text=True).strip() == 'bubblewrap 0.12.0'
    help_text = subprocess.check_output(['/usr/bin/bwrap', '--help'], text=True)
    assert all(name in help_text for name in ('--unshare-user', '--die-with-parent', '--ro-bind'))

    # Keep every compiled absolute reference path and every signed runtime leaf.
    suite_path = GRADER / 'private/evaluation_suite_v3.json'
    calibration = json.loads((GRADER / 'ladder/calibration-v1/calibration.json').read_text())
    assert sha(suite_path) == calibration['suite_sha256']
    case_paths = [Path(case['case_path']) for case in json.loads(suite_path.read_text())['real']]
    assert case_paths and all(path.is_absolute() and path.parts[-3:-1] == ('private', 'application_inputs')
                              for path in case_paths)
    old_grader = case_paths[0].parents[2]
    assert old_grader.parent == Path('/opt') and old_grader != GRADER
    assert all(path.parents[2] == old_grader for path in case_paths)
    reference_alias = Path('/opt/hc-reference')
    reference = old_grader / 'reference_runtime'
    target_reference = GRADER / 'reference_runtime'
    assert reference_alias.is_symlink() and os.readlink(reference_alias) == str(reference)
    assert reference.is_dir() and not reference.is_symlink()
    assert not target_reference.exists() and not target_reference.is_symlink()
    shutil.move(reference, target_reference)
    reference_alias.unlink()
    reference_alias.symlink_to(target_reference, target_is_directory=True)
    for old_name, protected in (
        ('hc-build-inputs', 'original_build_inputs'),
        ('hc-runtime', 'original_runtime'),
    ):
        old = Path('/opt') / old_name
        target = GRADER / protected
        assert old.is_dir() and not old.is_symlink() and not target.exists()
        shutil.move(old, target)
        old.symlink_to(target, target_is_directory=True)
    assert old_grader.is_dir() and not old_grader.is_symlink()
    original_grader = GRADER / 'original_grader'
    assert not original_grader.exists() and not original_grader.is_symlink()
    shutil.move(old_grader, original_grader)

    # Current public paths contain only the current handout and build inputs.
    shutil.rmtree('/app')
    Path('/app').mkdir()
    for name in ('source', 'tools', 'examples', 'task_candidate_adapter.c', 'build_candidate.py',
                 'evaluate.py', 'interface.py', 'config.yaml'):
        copy(STAGE / name, Path('/app') / name)
    copy(STAGE / 'tools', Path('/opt/task-tools'))
    for target in (Path('/app/tools/scientific_domains.json'), Path('/opt/task-tools/scientific_domains.json')):
        copy(GRADER / 'scientific_domains.json', target)
    cupdlpx_base = Path('/opt/task-build-inputs/cupdlpx-base')
    copy(STAGE / 'vendor', cupdlpx_base)
    spec = importlib.util.spec_from_file_location('_build_candidate', STAGE / 'build_candidate.py')
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    for relative in builder.EXACT_EDITABLE:
        (cupdlpx_base / relative).unlink(missing_ok=True)
    copy(GRADER / 'original_build_inputs/hc-zlib', Path('/opt/task-build-inputs/task-zlib'))
    pc = Path('/opt/task-build-inputs/task-zlib/share/pkgconfig/zlib.pc')
    pc.write_text(pc.read_text().replace('/opt/hc-build-inputs/hc-zlib', '/opt/task-build-inputs/task-zlib'))
    for name in ('build_candidate.py', 'task_candidate_adapter.c'):
        copy(STAGE / name, Path('/opt/task-build-inputs') / name)
    copy(GRADER / 'original_runtime/venv', Path('/opt/task-runtime/venv'))
    Path('/opt/task-runtime/artifact').mkdir()
    Path('/opt/task-runtime/runtime_manifest.json').symlink_to(GRADER / 'original_runtime/runtime_manifest.json')
    for target in (Path('/app/data/public'), Path('/opt/task-data/public')):
        copy(STAGE / 'public', target)
    subprocess.run(
        [
            '/usr/bin/python3',
            str(GRADER / 'provision_private_suite.py'),
            '--derive-from-suite',
            str(suite_path),
            '--split',
            'development_feedback',
            '--data-dir',
            '/opt/task-data/public',
            '--output',
            str(GRADER / 'private/development_feedback_suite_v3.json'),
            '--verify-inputs',
        ],
        env={**os.environ, 'PYTHONPATH': f'/opt/task-tools:{GRADER}'},
        check=True,
    )

    for source, destination in (
        ('/opt/task_infra/loop_test.py', '/usr/local/bin/loop-test'),
        ('/opt/task_infra/loop_test_server.py', '/usr/local/bin/loop_test_server.py'),
        (str(STAGE / 'main_jail.sh'), '/usr/local/bin/bwrap_launch.sh'),
        (str(STAGE / 'healthcheck.sh'), '/usr/local/bin/task_healthcheck.sh'),
        (str(STAGE / 'build_candidate.py'), '/usr/local/bin/task_build_candidate'),
    ):
        copy(Path(source), Path(destination))
        Path(destination).chmod(0o555)
    installer = Path('/opt/task_infra/install.sh').read_text()
    profile = installer.split("cat > /etc/profile.d/zz-task-venv.sh <<'EOF'", 1)[1].split('\n', 1)[1].split('\nEOF', 1)[0] + '\n'
    Path('/etc/profile.d/zz-task-venv.sh').write_text(profile)
    Path('/etc/profile.d/zz-task-venv.sh').chmod(0o644)
    for name in ('/usr/local/bin/hctest', '/usr/local/bin/oracle_server.py',
                 '/usr/local/bin/hc_healthcheck.sh', '/usr/local/bin/hc_build_candidate',
                 '/usr/local/bin/hc_dev', '/etc/profile.d/zz-hc-venv.sh'):
        Path(name).unlink(missing_ok=True)
    Path('/run/task').mkdir(exist_ok=True)
    Path('/run/task').chmod(0o755)
    Path('/var/log/loop-test.log').touch()
    Path('/var/log/loop-test.log').chmod(0o644)
    Path('/var/lib/task/evaluations').mkdir(parents=True, exist_ok=True)
    Path('/var/lib/task/evaluations').chmod(0o700)
    # The executor drops outer UID before opening its reference bind source.
    # Main isolation comes from its /opt mask; private inputs remain mode0700.
    GRADER.chmod(0o755)
    (GRADER / 'private').chmod(0o700)
    for path in (GRADER / 'private').rglob('*'):
        path.chmod(0o700 if path.is_dir() else 0o600)
    check_runtime(manifest)
    assert sha(Path('/opt/task-runtime/runtime_manifest.json')) == RUNTIME_SHA256
    print(json.dumps({'original_runtime_files_verified': len(manifest['files']),
                      'original_runtime_preserved': True, 'dependency_installs': 0,
                      'julia_invocations': 0, 'scientific_cases': 0}))


if __name__ == '__main__':
    main()
