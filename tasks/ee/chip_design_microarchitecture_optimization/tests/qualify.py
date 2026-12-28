"""Root, pre-agent installed identity/QC gate. No evaluation or calibration writes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess

TASK = Path('/opt/task_grader/noc')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while data:=f.read(1024*1024): h.update(data)
    return h.hexdigest()

def guest_cpu_identity(path=Path('/proc/cpuinfo')):
    """Bounded guest observation only; absence does not affect qualification."""
    result={'source':'/proc/cpuinfo','guest_reported':True,'physical_host_attested':False,
        'model_names':[],'vendors':[],'status':'unknown','truncated':False}
    try:
        limit=1024*1024
        with Path(path).open('rb') as stream:
            raw=stream.read(limit+1)
        result['truncated']=len(raw)>limit
        # Ignore an incomplete final line if the bounded read was truncated.
        raw=raw[:limit]
        if result['truncated']: raw=raw.rsplit(b'\n',1)[0] if b'\n' in raw else b''
        models=set(); vendors=set()
        for line in raw.decode('utf-8',errors='replace').splitlines():
            key, separator, value=line.partition(':')
            if not separator or not value.strip(): continue
            key=key.strip().lower(); value=value.strip()
            if key=='model name': models.add(value)
            elif key in ('vendor_id','vendor'): vendors.add(value)
        result.update(model_names=sorted(models),vendors=sorted(vendors))
        if models or vendors: result['status']='available'
    except OSError as exc:
        result.update(status='unavailable',error=type(exc).__name__,errno=exc.errno)
    return result

def main(lock):
    if os.geteuid()!=0: raise PermissionError('Root qualification required')
    delivery={'environment/_delivery/research_budget.py':'/opt/task_grader/noc/tests/research_budget.py',
        'environment/_delivery/initialize.py':'/opt/task_noc/delivery/initialize.py',
        'environment/_delivery/pdn.tcl':'/work/pdn_cut_pitch_r01/pdn.tcl'}
    for name, expected in lock['task_files'].items():
        # Harbor uploads the locked host tests/test.sh as its actual final entry;
        # the old private image copy of test.sh is not executed by that path.
        if name in delivery or (name != 'tests/test.sh' and name.startswith(('environment/', 'tests/'))):
            path=Path(delivery[name]) if name in delivery else TASK/name
            if path.is_symlink() or path.stat().st_uid != 0 or sha(path)!=expected:
                raise ValueError('Installed task mismatch: '+name)
    for name in ('tests/assets/evaluator.json','tests/assets/calibration.json'):
        if (TASK/name).stat().st_mode & 0o222:
            raise ValueError('QC asset must be frozen read-only: '+name)
    sys.path[:0]=[str(TASK/'tests'),str(TASK/'environment/build'),'/opt/task_infra']
    from pipeline.configuration import load_configuration, implementation_digest
    from pipeline.ladder import approved_ladder
    from source_inputs import read_inputs
    from rtl_snapshot import verify_snapshot
    from metadata import load_metadata
    implementation=implementation_digest(TASK)
    if implementation!=lock['implementation_sha256']: raise ValueError('Computation drift')
    config=load_configuration(TASK/'tests/assets/evaluator.json',TASK/'tests/assets/calibration.json',task=TASK)
    if (config.sha256!=lock['evaluation_sha256'] or config.calibration.manifest_sha256!=lock['calibration_sha256']
        or config.settings.payload_bits!=128): raise ValueError('Approved calibration/profile mismatch')
    ladder=TASK/'tests/ladder'
    approved_ladder(json.loads((ladder/'spec.json').read_text()),
        {level:load_metadata(ladder/level/'meta.yaml') for level in ('l1','l2','l3')},
        calibration_sha256=config.calibration.manifest_sha256,evaluation_sha256=config.sha256)
    if config.aggregate.cpu_equivalents>48 or config.aggregate.memory_mib>262144:
        raise ValueError('Calibrated aggregate does not fit production resources')
    ready=json.loads(Path('/opt/task_noc/delivery_state/ready.json').read_text())
    for name, expected in ready['frozen_files'].items():
        if sha(name)!=expected: raise ValueError('Cold initialization changed: '+name)
    source_manifest=Path('/work/src/gwaihir/task_bender_inputs.json')
    if sha(source_manifest)!=lock['source_manifest_sha256']: raise ValueError('Source manifest drift')
    read_inputs(Path('/work/src/gwaihir'),Path('/work/tools/bender'))
    source_lock=json.loads((TASK/'environment/source_lock.json').read_text())
    if sha('/opt/task_noc/public/source_lock.json')!=lock['task_files']['environment/source_lock.json']:
        raise ValueError('Public/source lock disagreement')
    if verify_snapshot(Path('/opt/task_noc/baseline'))['rtl_sha256']!=source_lock['baseline_hardware_sha256']:
        raise ValueError('Baseline source identity mismatch')
    software=json.loads(Path('/work/software/software_identity.json').read_text())
    sizes=[1024,2048,4096,8192,16384,32768]
    if software['sizes']!=sizes or set(software['programs'])!={'cheshire',*map(str,sizes)}:
        raise ValueError('Original six-size software inventory incomplete')
    for program in software['programs'].values():
        if sha(program['path'])!=program['sha256']:
            raise ValueError('Original software ELF changed')
    for name,expected in lock['installed_files'].items():
        if not name.startswith(('/opt/','/work/','/usr/','/OpenROAD-flow-scripts/')) or sha(name)!=expected:
            raise ValueError('Installed tool/profile drift: '+name)
    if lock['agent_profile']=='terminus':
        if shutil.which('tmux') is None:
            raise ValueError('Approved Terminus image must contain its reviewed tmux package')
        package=subprocess.check_output(['dpkg-query','-W','-f=${Version}', 'tmux'],text=True,timeout=10).strip()
        if package!=lock['tmux_package_version']:
            raise ValueError('Installed tmux package differs from reviewed version')
    cpus=len(os.sched_getaffinity(0))
    memory_kib=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemTotal:')))
    if cpus!=48 or memory_kib<250*1024*1024: raise ValueError('Observed VM resources insufficient')
    return {'qualified':True,'implementation_sha256':implementation,'evaluation_sha256':config.sha256,
        'calibration_sha256':config.calibration.manifest_sha256,'agent_profile':lock['agent_profile'],
        'visible_cpus':cpus,'memory_kib':memory_kib,'cpu_identity':guest_cpu_identity(),'physical_evaluation_executed':False}

if __name__=='__main__':
    print(json.dumps(main(json.loads(Path(sys.argv[1]).read_text()))))
