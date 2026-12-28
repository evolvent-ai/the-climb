"""Calibrate the installed single-accuracy rerun protocol on a complete panel."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path('/opt/task-study')
TESTS = Path('/opt/task_grader')
sys.path[:0] = ['/opt/task-tools', str(TESTS)]
from ladder_score import score_ladder
from lp_cases import case_source_path
from pipeline.step_2_evaluate import evaluate_methods
from reference_evidence import protocol_files, sha256, validate_report
from rerun_references import prepare_references
from run_submission import bind_report, prepare_submission
from runtime_evidence import require_h100, worker_record


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


(ROOT / 'attempt-logs').mkdir()
name = os.environ['TASK_STUDY_NAME']
index = int(name.rsplit('-', 1)[1])
confirmation = 'confirmation' in name
suite_path = (ROOT / f'jobs/sparse-linear-programming/private/confirmation-v2/suite-{index}.json'
              if confirmation else TESTS / 'private/evaluation_suite_v3.json')
suite = json.loads(suite_path.read_text())
spec = json.loads((TESTS / 'ladder/spec.json').read_text())
catalog = json.loads((TESTS / '_solution/sources.json').read_text())
protocol = protocol_files(TESTS, Path('/opt/task-tools'), Path('/opt/task-build-inputs'))
shutil.copyfile('/opt/task-runtime/runtime_manifest.json', ROOT / 'runtime_manifest.json')
started = time.monotonic()
report = {'complete': False, 'started_unix': time.time(), 'hardware': require_h100(),
          'suite_sha256': sha256(suite_path), 'protocol_files': protocol,
          'targets': spec['targets'], 'metric': spec['metric'],
          'data_files': {c['case_path']: sha256(case_source_path(c, private_root=TESTS / 'private')) for c in suite['real']},
          'arms': {}}
save(ROOT / 'result.json', report)
work = ROOT / 'build'
work.mkdir()
prepared = prepare_references(TESTS, catalog, work, ROOT)
if not confirmation:
    candidate_work = work / 'candidate'
    candidate_work.mkdir()
    candidate = prepare_submission('candidate', work / 'L2/source', candidate_work,
                                   ROOT / 'candidate.progress.json')
    prepared = (candidate, *prepared)
report['method_order'] = [p.execution.name for p in prepared]
save(ROOT / 'result.json', report)
for p in prepared:
    print(json.dumps({'built': p.execution.name, 'seconds': p.build_seconds}), flush=True)
reports = evaluate_methods(tuple(p.execution for p in prepared), suite_path,
    candidate_exec_path=Path('/opt/task_infra/candidate_exec.py'),
    venv_dir=Path('/opt/task-runtime/venv'), schedule_path=ROOT / 'schedule.json')
for method in prepared:
    name = method.execution.name
    measured = bind_report(method, reports[name])
    validate_report(measured, suite, reports[name]['records'])
    path = ROOT / f'{name}.json'
    save(path, measured)
    save(ROOT / f'{name}.worker.json', worker_record(path,
        sandbox_id=os.environ['TASK_STUDY_SANDBOX_ID'], cpus=32, memory_mb=65536, protocol=protocol))
    report['arms'][name] = measured
    save(ROOT / 'result.json', report)
scores = {'baseline': 0.0, **{r: reports[r]['aggregate']['overall'] for r in ('L1','L2','L3')}}
score_ladder(0.0, scores, tolerance=spec['tie_tolerance'], gamma=spec['horizon']['gamma'])
if not confirmation:
    candidate, reference = reports['candidate'], reports['L2']
    if candidate['candidate_source_tree_sha256'] != reference['candidate_source_tree_sha256']:
        raise ValueError('replay source differs')
    difference = abs(candidate['aggregate']['overall'] - scores['L2'])
    report['same_source_L2'] = {'absolute_difference': difference,
        'tolerance': spec['tie_tolerance'], 'passed': difference <= spec['tie_tolerance']}
    save(ROOT / 'result.json', report)
    if difference > spec['tie_tolerance']:
        raise ValueError('same-source paired evaluation is unstable')
command_wall = time.monotonic() - started
report.update(complete=True, finished_unix=time.time(), scores=scores,
              command_wall_seconds=command_wall)
save(ROOT / 'result.json', report)
print(json.dumps({'complete': True, 'scores': scores, 'seconds': command_wall}), flush=True)
