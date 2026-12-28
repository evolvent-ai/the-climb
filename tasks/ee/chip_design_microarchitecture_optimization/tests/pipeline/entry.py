"""Installed paths and environment for the two private evaluator entrypoints."""

import os
from pathlib import Path

from .controller import evaluate_submission


TASK = Path(__file__).resolve().parents[2]
CONFIGURATION = TASK / 'tests/assets/evaluator.json'
CALIBRATION = TASK / 'tests/assets/calibration.json'


def sanitize_environment() -> None:
    os.environ['PATH'] = '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'
    for name in ('PYTHONPATH', 'PYTHONSTARTUP', 'PYTHONHOME', 'VIRTUAL_ENV', 'TASK_INFRA_DIR',
                 'TASK_NOC_RESOURCE_PARENT', 'TASK_SOCK', 'TMPDIR', 'TEMP', 'TMP'):
        os.environ.pop(name, None)


def run_installed() -> dict:
    return evaluate_submission(Path('/app'), task=TASK, configuration=CONFIGURATION,
                               calibration=CALIBRATION, private_root=Path('/var/lib/task-noc/evaluations'),
                               bundle_parent=Path('/models'), lock=Path('/var/lib/task-noc/evaluation.lock'))
