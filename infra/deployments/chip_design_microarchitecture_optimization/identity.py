"""Offline identity checks; never creates calibration or approval records."""
import hashlib
import json
from pathlib import Path
import re
import tomllib
import policy

HERE = Path(__file__).resolve().parent

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024 * 1024): digest.update(chunk)
    return digest.hexdigest()

def content(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def core_files(task):
    patterns = ('environment/build/*.py','environment/physical/*.py','environment/physical/*.sv',
        'environment/simulation/*.sv','environment/physical/*.tcl','environment/simulation/*.py',
        'environment/simulation/*.svh','environment/simulation/*.cpp','environment/vendor/*.v',
        'tests/_handout/**/*.sv','tests/pipeline/*.py')
    paths = [p for pattern in patterns for p in task.glob(pattern)]
    paths += [task/name for name in ('environment/source_lock.json','environment/feedback.py',
        'tests/loop_test_cli.py','tests/verify.py','tests/evaluation_worker.py','tests/retention_worker.py')]
    return {str(p.relative_to(task)):sha(p) for p in sorted(paths)}

def checked_map(root, expected):
    if not isinstance(expected, dict) or not expected:
        raise ValueError('Missing pinned file map')
    for name, digest in expected.items():
        p = Path(name)
        if p.is_absolute() or '..' in p.parts or (root/p).is_symlink() or sha(root/p) != digest:
            raise ValueError('Pinned file mismatch: '+name)

def envelope(path):
    record = json.loads(path.read_text())
    if record.get('sha256') != content(record['contents']) or record['contents'].get('release_blocked') is not False:
        raise ValueError('Missing real QC approval: '+str(path))
    return record

def check_task_metadata(config):
    if config['environment']['cpus']!=48 or config['environment']['memory_mb']!=262144:
        raise ValueError('Task resources differ from the qualification profile')


def load(task):
    path = HERE/'approved_lock.json'
    if policy.APPROVED_LOCK_SHA256 is None:
        raise ValueError('Production image/calibration lock has not been approved and pinned')
    if sha(path) != policy.APPROVED_LOCK_SHA256:
        raise ValueError('Deployment lock digest mismatch')
    record = json.loads(path.read_text())
    if (record.get('format') != 1 or record.get('approved') is not True
        or record.get('approval_scope') != 'qualification_trial'):
        raise ValueError('Qualification trial deployment is not approved')
    if not re.fullmatch(r'im-[A-Za-z0-9]+', record['image_id']):
        raise ValueError('Expected exactly one private Modal image ID')
    if record.get('agent_profile') not in ('native','terminus','oracle') or record.get('implementation_sha256') != policy.IMPLEMENTATION:
        raise ValueError('Unapproved agent/computation profile')
    needed = {'/work/pdn_cut_pitch_r01/pdn.tcl','/opt/task_grader/noc/tests/research_budget.py','/usr/local/bin/bwrap_launch.sh',
        '/opt/task_infra/loop_test.py','/work/tools/bender','/work/software/software_identity.json',
        '/opt/task_noc/delivery/initialize.py',
        '/opt/task_infra/candidate_exec.py',
        '/opt/task_infra/candidate_exec_v2.py',
        '/opt/task_infra/metadata.py',
        '/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad',
        '/OpenROAD-flow-scripts/tools/install/yosys/bin/yosys'}
    if not needed <= record.get('installed_files',{}).keys():
        raise ValueError('Incomplete installed runtime identity')
    if record['agent_profile']=='terminus':
        if (record.get('tmux_package_version')!='3.2a-4ubuntu0.2' or
            record['installed_files'].get('/usr/bin/tmux')!='6684c9b0bd4af08461f9e476e0abee9c3f08daa5d55ed6fb7c663c000e09f83d'):
            raise ValueError('Terminus requires the actually probed tmux identity')
    if record['resources'] != {'cpu':48,'memory_mib':262144,'ttl_seconds':57600,'runtime':'vm'}:
        raise ValueError('Production resources differ from fixed profile')
    checked_map(HERE,record['bridge_files'])
    required_bridge = {'identity.py','production_modal.py','launch.py',
        'launcher.py','profiles.py','guard.py','cleanup.py','native_adapter.py'}
    if record['agent_profile']=='oracle':
        required_bridge.add('oracle_profile.py')
    if set(record['bridge_files']) != required_bridge:
        raise ValueError('Incomplete bridge identity')
    checked_map(task,record['task_files'])
    core = core_files(task)
    if len(core) != 75 or content(core) != policy.IMPLEMENTATION:
        raise ValueError('Frozen computation identity changed')
    required = set(core) | {'task.toml','instruction.md','environment/_delivery/research_budget.py','environment/_delivery/initialize.py',
        'environment/_delivery/pdn.tcl','tests/test.sh','tests/qualify.py',
        'tests/assets/evaluator.json','tests/assets/calibration.json','tests/ladder/spec.json',
        'tests/ladder/l1/meta.yaml','tests/ladder/l2/meta.yaml','tests/ladder/l3/meta.yaml'}
    if record['agent_profile']=='oracle':
        required.update(str(p.relative_to(task)) for p in (task/'solution').rglob('*') if p.is_file())
    if not required <= record['task_files'].keys():
        raise ValueError('Missing source/profile/calibration identity')
    delivery = {'environment/_delivery/research_budget.py':'/opt/task_grader/noc/tests/research_budget.py',
        'environment/_delivery/initialize.py':'/opt/task_noc/delivery/initialize.py',
        'environment/_delivery/pdn.tcl':'/work/pdn_cut_pitch_r01/pdn.tcl'}
    if any(record['task_files'][local] != record['installed_files'][remote] for local,remote in delivery.items()):
        raise ValueError('Canonical deployment bytes disagree with installed-path identities')
    config = tomllib.loads((task/'task.toml').read_text())
    check_task_metadata(config)
    evaluator=envelope(task/'tests/assets/evaluator.json')
    calibration=envelope(task/'tests/assets/calibration.json')
    if (evaluator['sha256'] != record['evaluation_sha256'] or
        calibration['sha256'] != record['calibration_sha256'] or
        evaluator['contents']['implementation_sha256'] != policy.IMPLEMENTATION or
        calibration['contents']['evaluation_sha256'] != evaluator['sha256'] or
        calibration['contents']['payload_bits'] != 128):
        raise ValueError('Evaluator/calibration/128-bit identity mismatch')
    # The pinned lock records maintainer-reviewed real evidence; a digest alone
    # is not a legal clearance or proof that an unreviewed image is clean.
    for name in ('image_review','deployment_smoke'):
        evidence=record['evidence'][name]
        if evidence.get('passed') is not True or evidence.get('image_id') != record['image_id'] or not re.fullmatch('[0-9a-f]{64}',evidence.get('receipt_sha256','')):
            raise ValueError('Missing reviewed same-image evidence: '+name)
    return record


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Verify the pinned Microarchitecture source and deployment identity.')
    parser.add_argument('task', type=Path)
    load(parser.parse_args().task)
    print('Microarchitecture source and deployment identity verified.')
