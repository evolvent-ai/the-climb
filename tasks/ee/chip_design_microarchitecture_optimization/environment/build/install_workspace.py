"""Assemble the public starter and pinned baseline after source/tool installation."""

import hashlib
import json
from pathlib import Path
import subprocess

from rtl_snapshot import snapshot
from source_inputs import collect, MANIFEST


def main():
    environment = Path(__file__).resolve().parents[1]
    lock = json.loads((environment / 'source_lock.json').read_text())
    gwaihir = Path('/work/src/gwaihir')
    floo = Path(subprocess.check_output([
        '/work/tools/bender', '-d', str(gwaihir), '--local', '--git-submodules', 'false',
        '--suppress', 'W22', 'path', 'floo_noc'], text=True).strip())
    subprocess.run(['git', 'clone', '--no-hardlinks', str(floo), '/app'], check=True)
    revision = subprocess.check_output(['git', '-C', '/app', 'rev-parse', 'HEAD'], text=True).strip()
    if revision != lock['floo_noc']['commit']:
        raise ValueError('The installed starter differs from the fixed upstream commit')
    baseline = Path('/opt/task_noc/baseline')
    identity = snapshot(floo, baseline)
    if identity['rtl_sha256'] != lock['baseline_hardware_sha256']:
        raise ValueError('The installed hardware context differs from its measured baseline')
    for name in ('hw/floo_pkg.sv', 'hw/synth/floo_synth_nw_2tiles.sv'):
        if (Path('/app') / name).read_bytes() != (baseline / name).read_bytes():
            raise ValueError(f'Fixed baseline file differs from the upstream starter: {name}')
    source_inputs = gwaihir / MANIFEST
    with source_inputs.open('x') as output:
        output.write(json.dumps(collect(gwaihir, Path('/work/tools/bender')), indent=2) + '\n')
    source_inputs.chmod(0o444)
    root = Path('/opt/task_noc/manifests')
    root.mkdir(parents=True)
    record = {
        'floo_noc_commit': revision, 'baseline_hardware_sha256': identity['rtl_sha256'],
        'bender_lock_sha256': hashlib.sha256((gwaihir / 'Bender.lock').read_bytes()).hexdigest(),
        'bender_inputs_sha256': hashlib.sha256(source_inputs.read_bytes()).hexdigest(),
        'software': json.loads(Path('/work/software/software_identity.json').read_text()),
        'release_calibrated': False,
    }
    (root / 'installation.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
