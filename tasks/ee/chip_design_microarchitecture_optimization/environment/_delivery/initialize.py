"""Deployment-owned, pre-agent initialization; never invoke in an OCI build."""
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import urllib.request
import zipfile

URL = 'https://ww1.microchip.com/downloads/en/DeviceDoc/24xx1025_Verilog_Model.zip'
ZIP_SHA = '514b31b863de65063e5e1d82cbc38c80b33b308424473386aed49878358ffb78'
MODEL_SHA = 'a81600ee6afb2ee9c4e0d67b6ab640136c7cef5f250d911d5f3bacaca80c009e'
PDN = Path('/work/pdn_cut_pitch_r01/pdn.tcl')
PDN_SHA = 'fd571f2a131207f2d1e592e535d1536ce8e758e66fd511023f2d13f0a5f25100'
PUBLIC = Path('/opt/task_noc/public')
PRIVATE = Path('/opt/task_grader/noc/environment')
STATE = Path('/opt/task_noc/delivery_state')

import sys
sys.path.insert(0, str(PRIVATE / 'build'))
from postroute_scripts import verify as verify_postroute_scripts, SCRIPTS, IDENTITY


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch_model():
    with urllib.request.urlopen(URL, timeout=25) as response:
        archive = response.read(20000)
    if sha(archive) != ZIP_SHA:
        raise ValueError('Official ZIP identity mismatch')
    with zipfile.ZipFile(io.BytesIO(archive)) as package:
        model = package.read('24FC1025.v')
    if sha(model) != MODEL_SHA:
        raise ValueError('Official model identity mismatch')
    return model


def install_exact(target, data, expected):
    if sha(data) != expected:
        raise ValueError('Input identity mismatch')
    if target.is_symlink():
        raise ValueError('Model must not be a symlink')
    if target.exists():
        if sha(target.read_bytes()) != expected:
            raise ValueError('Existing model identity mismatch')
    else:
        # Exclusive creation, no overwrite. An interrupted write fails closed on retry.
        with target.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    target.chmod(0o444)


def validate_record(record):
    postroute = verify_postroute_scripts()
    required = {str(SCRIPTS / name): value['sha256'] for name, value in postroute['files'].items()}
    required[str(IDENTITY)] = postroute['manifest_sha256']
    if any(record['frozen_files'].get(name) != digest for name, digest in required.items()):
        raise ValueError('Ready record lacks fixed post-route script identities')
    if record['frozen_files'].get(str(PDN)) != PDN_SHA:
        raise ValueError('Ready record lacks the fixed QC PDN identity')
    for name, expected in record['frozen_files'].items():
        path = Path(name)
        if path.is_symlink() or sha(path.read_bytes()) != expected:
            raise ValueError(f'Frozen input changed: {name}')
        if path.stat().st_uid != 0 or path.stat().st_mode & 0o222:
            raise ValueError(f'Frozen input is not root-owned and read-only: {name}')


def initialize():
    if os.geteuid() != 0:
        raise PermissionError('Deployment initialization requires root before agent setup')
    STATE.mkdir(mode=0o700, exist_ok=True)
    with (STATE / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = STATE / 'ready.json'
        if receipt.exists():
            validate_record(json.loads(receipt.read_text()))
            return
        # Fail before fetching models or cloning /app if the packaged PDN is absent/drifted.
        postroute = verify_postroute_scripts()
        initial = {str(SCRIPTS / name): value['sha256'] for name, value in postroute['files'].items()}
        initial.update({str(IDENTITY): postroute['manifest_sha256'], str(PDN): PDN_SHA})
        validate_record({'frozen_files': initial})
        cheshire = Path(subprocess.check_output([
            '/work/tools/bender', '-d', '/work/src/gwaihir', '--local',
            '--git-submodules', 'false', '--suppress', 'W22', 'path', 'cheshire'], text=True).strip())
        models = cheshire / 'target/sim/models'
        models.mkdir(parents=True, exist_ok=True)
        source_lock = json.loads((PUBLIC / 'source_lock.json').read_text())
        if source_lock['simulation_models']['24FC1025.v']['sha256'] != MODEL_SHA:
            raise ValueError('Frozen source lock identity mismatch')
        model = models / '24FC1025.v'
        install_exact(model, fetch_model(), MODEL_SHA)
        flash = models / 's25fs512s.v'
        install_exact(flash, (PUBLIC / 'vendor/s25fs512s.v').read_bytes(),
                      source_lock['simulation_models']['s25fs512s.v']['sha256'])
        # Record the execution machine, whose CPU sysfs is absent in BuildKit.
        subprocess.run(['python3', str(PRIVATE / 'build/bootstrap.py'),
                        'inspect', '--root', '/work'], check=True)
        subprocess.run(['python3', str(PRIVATE / 'build/install_workspace.py')], check=True)
        paths = [PDN, model, flash, Path('/work/src/gwaihir/task_bender_inputs.json'),
                 Path('/opt/task_noc/manifests/installation.json'),
                 Path('/work/tool_identity.json'), IDENTITY,
                 *[SCRIPTS / name for name in postroute['files']]]
        for path in paths:
            path.chmod(0o444 | (path.stat().st_mode & 0o111))
        record = {'format': 1, 'official_url': URL, 'zip_sha256': ZIP_SHA,
                  'model_sha256': MODEL_SHA,
                  'frozen_files': {str(path): sha(path.read_bytes()) for path in paths},
                  'original_system_executed': False, 'release_calibrated': False}
        validate_record(record)
        temporary = STATE / 'ready.tmp'
        temporary.write_text(json.dumps(record, indent=2) + '\n')
        temporary.chmod(0o400)
        temporary.replace(receipt)


if __name__ == '__main__':
    initialize()
