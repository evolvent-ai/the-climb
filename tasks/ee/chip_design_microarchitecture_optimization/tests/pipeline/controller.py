"""One private, serialized evaluation for both feedback and final verification."""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import time
import uuid

from .configuration import EvaluatorConfiguration, load_configuration
from .step_2_runner import bind_physical_point, evaluation_feedback, write_json
from .feedback import PhysicalResult, TestResult, summarize
from .system_stage import run_controller
from resource_limits import ResourceLimits
from network_context import verify_context
from rtl_snapshot import verify_snapshot


RETENTION_RESOURCES = ResourceLimits(1, 256)
# The existing supervisor can wait 15 seconds and then another 15 after TERM.
SUPERVISOR_REAP_SECONDS = 30.0


def reaped_peak(execution: dict) -> int:
    """Accept a removed native group, or proof that no child was launched."""
    native = execution.get('resources')
    if native is None:
        if 'child_pid' not in execution or execution['child_pid'] is not None:
            raise RuntimeError('Native cleanup evidence is missing for a launched process')
        return 0
    if native.get('backend') != 'native cgroup v2' or native.get('remaining_pids') != []:
        raise RuntimeError('The native group was not proven fully reaped')
    group = native.get('cgroup')
    if (type(group) is not str or not group or not Path(group).is_absolute()
            or '..' in Path(group).parts):
        raise RuntimeError('Native resource group path is missing or invalid')
    if Path(group).exists() or Path(group).is_symlink():
        raise RuntimeError('The native resource group is still present')
    peak = native['peak_memory_bytes']
    if type(peak) is not int or peak < 0:
        raise RuntimeError('Invalid native peak-memory measurement')
    return peak


def run_retention(workspace: Path, *, task: Path, directory: Path, lock: Path,
                  deadline: float) -> dict:
    """Run fixed trusted cleanup after work reaping, within the same deadline."""
    timeout = deadline - time.monotonic() - SUPERVISOR_REAP_SECONDS
    retention = {'execution': None, 'result': None, 'peak_memory_bytes': 0,
                 'deadline_monotonic_s': deadline, 'reap_reserve_s': SUPERVISOR_REAP_SECONDS,
                 'timeout_s': max(0, timeout)}
    try:
        if timeout <= 0:
            retention['error'] = 'Insufficient remaining evaluation budget for retention and reaping'
            return retention
        receipt = directory / 'retention_worker.json'
        execution = run_controller(
            [sys.executable, '-I', str(task / 'tests/retention_worker.py'), str(workspace), str(receipt)],
            directory / 'retention_controller', timeout=timeout,
            resources=RETENTION_RESOURCES, serialization_lock=lock,
        )
        retention['execution'] = execution
        retention['peak_memory_bytes'] = reaped_peak(execution)
        try:
            result = json.loads(receipt.read_text())
            if not isinstance(result, dict) or type(result.get('ok')) is not bool:
                raise ValueError('Malformed private retention receipt')
            retention['result'] = result
        except (OSError, ValueError, TypeError) as error:
            retention['error'] = f'Retention receipt unavailable: {type(error).__name__}: {error}'
        if execution['exit_code'] != 0 or execution['timed_out'] or execution['cancelled']:
            retention['error'] = 'The retention controller did not finish successfully'
        return retention
    except Exception as error:
        retention['error'] = f'Retention supervision failed: {type(error).__name__}: {error}'
        raise
    finally:
        write_json(directory / 'retention.json', retention)


def interrupted_record(workspace: Path, config: EvaluatorConfiguration, *, timed_out: bool) -> dict:
    """Recover only atomic, grader-owned audited outcomes after jobs are reaped.

    An unfinished point contributes nothing. A completed and audited point
    remains eligible if another clock hits the whole-call deadline.
    """
    record = json.loads((workspace / 'receipt.json').read_text())
    if not record['test_result']['ok']:
        if record.get('system') is None:
            record['test_result'] = asdict(TestResult(False, 'timeout' if timed_out else 'build'))
        record['physical'] = []
        return record
    context = verify_context(workspace / 'network_context')
    if (context != record['network_context']
            or verify_snapshot(workspace / 'rtl')['rtl_sha256'] != context['rtl_sha256']):
        raise ValueError('Common source identity changed before interrupted-result recovery')
    if len(record['physical']) == 5:
        return record
    # The checkpoint is written before any physical job is launched.
    identity = record.get('rtl_sha256') or record['system']['capture']['rtl_sha256']
    record['rtl_sha256'] = identity
    progress = workspace / 'physical_progress.json'
    points = json.loads(progress.read_text()) if progress.exists() else [None] * 5
    if not isinstance(points, list) or len(points) != 5:
        raise ValueError('Invalid private physical progress record')
    record['physical'] = [bind_physical_point(point, record['system']) if point is not None else {
        'clock_ps': clock, 'rtl_sha256': identity,
        'result': asdict(PhysicalResult(None, timed_out=timed_out)),
        'error': 'The whole-call controller ended before this point was audited',
    } for point, clock in zip(points, config.calibration.clock_periods_ps)]
    return record


def evaluate_submission(source: Path, *, task: Path, configuration: Path, calibration: Path,
                        private_root: Path, bundle_parent: Path, lock: Path) -> dict:
    started = time.monotonic()
    config = load_configuration(configuration, calibration, task=task)
    private_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    bundle_parent.mkdir(parents=True, exist_ok=True)
    lock.parent.mkdir(parents=True, exist_ok=True)
    # The surviving supervisor owns the lock through cgroup cleanup, so a
    # cancelled caller cannot release it while its old jobs are still alive.
    directory = Path(tempfile.mkdtemp(prefix='evaluation-', dir=private_root))
    workspace = directory / 'run'
    request = directory / 'request.json'
    bundle = bundle_parent / ('task-noc-' + uuid.uuid4().hex)
    write_json(request, {'configuration': str(configuration), 'calibration': str(calibration),
                         'source': str(source), 'workspace': str(workspace),
                         'bundle_root': str(bundle)})
    # The outer limit includes code/configuration verification in the
    # worker and all nested stage controllers. Reserve the full cleanup budget
    # for work reaping, bounded retention and retention reaping.
    remaining = config.limits.total_seconds - (time.monotonic() - started)
    if remaining <= config.limits.cleanup_seconds:
        raise TimeoutError('Configuration validation exhausted the evaluation budget')
    execution = run_controller(
        [sys.executable, '-I', str(task / 'tests/evaluation_worker.py'), str(request)],
        directory / 'controller', timeout=remaining - config.limits.cleanup_seconds,
        resources=config.aggregate, serialization_lock=lock,
    )
    try:
        work_peak = reaped_peak(execution)
    except Exception as error:
        write_json(directory / 'retention.json', {
            'execution': None, 'result': None,
            'error': f'Retention refused before work reaping: {type(error).__name__}: {error}',
        })
        raise
    retention = run_retention(workspace, task=task, directory=directory, lock=lock,
                              deadline=started + config.limits.total_seconds)
    complete = execution['exit_code'] == 0 and not execution['timed_out'] and not execution['cancelled']
    if complete:
        record = json.loads((workspace / 'receipt.json').read_text())
    elif (workspace / 'receipt.json').exists():
        record = interrupted_record(workspace, config,
                                    timed_out=execution['timed_out'] or execution['cancelled'])
    else:
        record = None
    wall = time.monotonic() - started
    peak = max(work_peak, retention['peak_memory_bytes']) / 1024**3
    feedback = (evaluation_feedback(record, config.calibration, wall_time_s=wall,
                                    peak_memory_gib=peak) if record is not None else
                summarize(TestResult(False, 'timeout' if execution['timed_out'] or execution['cancelled']
                                     else 'build'), (), config.calibration.normalization,
                          wall_time_s=wall, peak_memory_gib=peak))
    result = {'feedback': feedback, 'execution': execution, 'record': record, 'retention': retention,
              'peak_memory_measurement': {
                  'method': 'Maximum of sequential native work and retention cgroup memory.peak; '
                            'includes descendants and charged file cache; excludes supervising '
                            'processes and the calling controller outside those groups',
                  'work_bytes': work_peak, 'retention_bytes': retention['peak_memory_bytes'],
              },
              'configuration_sha256': config.sha256,
              'calibration_sha256': config.calibration.manifest_sha256,
              'private_directory': str(directory), 'bundle_root': str(bundle)}
    write_json(directory / 'result.json', result)
    return result
