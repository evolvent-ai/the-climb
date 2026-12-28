"""Run a trusted stage controller with measured native process-tree limits.

The request belongs to the grader. Candidate RTL is consumed only by the
existing capture and shared-executor paths inside the stage implementation.
"""

from dataclasses import asdict
import json
from pathlib import Path
import sys
from threading import Event

from .feedback import PhysicalResult, TestResult
from .system_stage import run_controller
from resource_limits import ResourceLimits


def json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return value


def run_limited_stage(kind: str, arguments: dict, workspace: Path, *,
                      limits: ResourceLimits, timeout: float,
                      cancel_event: Event | None = None) -> dict:
    if kind not in {'system', 'physical'}:
        raise ValueError('Unknown trusted stage')
    control = workspace.with_name(workspace.name + '_controller')
    control.mkdir(parents=True, exist_ok=False)
    request = control / 'request.json'
    request.write_text(json.dumps({'kind': kind, 'arguments': json_value(arguments)},
                                  indent=2, allow_nan=False) + '\n')
    execution = run_controller(
        [sys.executable, '-I', str(Path(__file__).with_name('stage_worker.py')), str(request)],
        control / 'process', timeout=timeout, resources=limits, cancel_event=cancel_event,
    )
    receipt = workspace / 'receipt.json'
    if execution['exit_code'] == 0 and not execution['timed_out'] and not execution['cancelled']:
        result = json.loads(receipt.read_text())
    else:
        timed_out = execution['timed_out'] or execution['cancelled']
        result = {'result': asdict(TestResult(False, 'timeout' if timed_out else 'build'))
                  if kind == 'system' else asdict(PhysicalResult(None, timed_out=timed_out)),
                  'error': 'The resource-limited stage controller did not finish'}
        if kind == 'physical':
            result.update(clock_ps=arguments['clock_ps'],
                          rtl_sha256=arguments['expected_rtl_sha256'])
    result['resource_execution'] = execution
    (control / 'receipt.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result
