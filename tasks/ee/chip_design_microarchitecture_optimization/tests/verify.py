#!/usr/bin/env python3
"""Final source rerun, then the QC-approved ladder reward."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/opt/task_infra")
from ladder_scoring import score_detail
from metadata import load_metadata
from pipeline.configuration import load_configuration
from pipeline.entry import CALIBRATION, CONFIGURATION, TASK, run_installed, sanitize_environment
from pipeline.step_2_runner import write_json
from pipeline.ladder import approved_ladder, reward


def evaluation_diagnostics(result: dict) -> dict:
    """Extract per-size cycles and raw delay measurements for private diagnostics."""
    record = result['record'] or {}
    cycles = (record.get('system') or {}).get('cycles') or {}
    return {
        'total_cycles': {str(int(k)): v['total_cycles']
                         for k, v in sorted(cycles.items(), key=lambda kv: int(kv[0]))},
        'raw_delay_ps': {f"{p['clock_ps']:g}": p['result']['costs'][1]
                         for p in record.get('physical', ())
                         if p['result']['costs'] is not None},
    }


def main() -> int:
    sanitize_environment()
    directory = Path('/logs/verifier')
    directory.mkdir(parents=True, exist_ok=True)
    detail = {'reward': 0.0, 'reference_failed': True, 'evaluation_completed': False,
              'host_timeout': False}
    try:
        drained = subprocess.run([sys.executable, '-I', '/opt/task_infra/loop_test.py', 'drain'],
                                 capture_output=True, text=True, timeout=40,
                                 env={'PATH': '/usr/local/bin:/usr/bin:/bin'})
        if drained.returncode != 0 or json.loads(drained.stdout).get('ok') is not True:
            raise RuntimeError('The feedback service did not drain')
        config = load_configuration(CONFIGURATION, CALIBRATION, task=TASK)
        ladder = TASK / 'tests/ladder'
        references = approved_ladder(json.loads((ladder / 'spec.json').read_text()),
            {level: load_metadata(ladder / level / 'meta.yaml')
             for level in ('l1', 'l2', 'l3')},
            calibration_sha256=config.calibration.manifest_sha256, evaluation_sha256=config.sha256)
        detail['reference_failed'] = False
        with redirect_stdout(sys.stderr):
            result = run_installed()
        if (result['configuration_sha256'] != config.sha256
                or result['calibration_sha256'] != config.calibration.manifest_sha256):
            raise ValueError('References and evaluation use different private assets')
        feedback = result['feedback']
        host_timeout = not feedback['testbench_ok'] and feedback['failure_class'] == 'timeout'
        detail.update(reward(feedback['score'], references, valid=not host_timeout),
                      evaluation_completed=not host_timeout, host_timeout=host_timeout,
                      feedback=feedback, diagnostics=evaluation_diagnostics(result))
    except (subprocess.TimeoutExpired, TimeoutError) as error:
        detail.update(reward=0.0, host_timeout=True, error=f'{type(error).__name__}: {error}')
        print(detail['error'], file=sys.stderr)
    except Exception as error:
        detail.update(reward=0.0, error=f'{type(error).__name__}: {error}')
        print(detail['error'], file=sys.stderr)
    write_json(directory / 'reward_detail.json', score_detail(detail))
    write_json(directory / 'reward.json', {'reward': detail['reward']})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
