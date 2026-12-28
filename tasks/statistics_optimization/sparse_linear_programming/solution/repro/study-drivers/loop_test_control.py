"""Exercise the installed full loop-test using the starter or an all-timeout source."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path('/opt/task-study')
(ROOT / 'attempt-logs').mkdir()
stalled = os.environ['TASK_STUDY_NAME'].endswith('stalled')
if stalled:
    source = Path('/app/source/src/solver.cu')
    text = source.read_text()
    marker = 'cupdlpx_result_t *optimize(const pdhg_parameters_t *params, const lp_problem_t *original_problem)\n{'
    if text.count(marker) != 1:
        raise ValueError('starter optimization entrypoint changed')
    source.write_text('#include <unistd.h>\n' + text.replace(marker, marker+'\n    for (;;) sleep(1);',1))
report = {'complete': False, 'control': 'stalled' if stalled else 'starter',
          'started_unix': time.time()}
(ROOT / 'result.json').write_text(json.dumps(report))
subprocess.run(['/usr/local/bin/task_healthcheck.sh'],check=True,timeout=180)
started = time.monotonic()
result = subprocess.run(['/opt/task_infra/bwrap_launch.sh','loop-test','submit'],
    capture_output=True,text=True,timeout=5420)
report.update(command_wall_seconds=time.monotonic()-started,returncode=result.returncode,
              stdout=result.stdout,stderr=result.stderr)
print(json.dumps({k:v for k,v in report.items() if k!='stderr'}),flush=True)
(ROOT / 'result.json').write_text(json.dumps(report,indent=2)+'\n')
result.check_returncode()
receipts=[p for p in Path('/var/lib/task/evaluations').glob('*.json') if not p.name.endswith('.progress.json')]
if len(receipts)!=1:
    raise ValueError('expected one actual loop-test receipt')
receipt=receipts[0]
actual=json.loads(receipt.read_text())
if not actual['complete']:
    raise ValueError('installed full loop-test was incomplete')
measured=actual['report']
if measured['case_count']!=20 or measured['expected_case_count']!=20:
    raise ValueError('loop-test did not run the complete 20-LP panel')
if report['command_wall_seconds']>=5400:
    raise ValueError('complete loop-test exceeded the 90-minute budget')
if stalled and any(a['run_status']!='timeout' for c in measured['records'] for a in c['attempts']):
    raise ValueError('stall control did not exhaust every process cap')
if json.loads(result.stdout)['scores']['optimization']!=measured['aggregate']['overall']:
    raise ValueError('public score differs from the measured full panel')
shutil.copyfile(receipt,ROOT/'loop-test.receipt.json')
for suffix in ('.progress.json','.progress.source.tar.gz','.progress.binary'):
    shutil.copyfile(receipt.with_suffix(suffix),ROOT/('loop-test'+suffix))
report.update(complete=True,report=measured,finished_unix=time.time(),
    including_full_build_allowance_seconds=report['command_wall_seconds']-measured['build_seconds']+300)
(ROOT/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
subprocess.run(['loop-test','drain'],check=True,timeout=30)
