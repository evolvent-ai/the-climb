"""Run the checked-in author data recipe in a fresh CPU sandbox."""
from pathlib import Path
import runpy
import shutil
import sys

ROOT = Path('/opt/task-study')
TASK = ROOT / 'tasks/statistics_optimization/sparse_linear_programming'
(ROOT / 'attempt-logs').mkdir()
script = TASK / 'solution/repro/prepare_application_data.py'
sys.argv = [str(script), '--output', str(ROOT / 'reproduced-data')]
runpy.run_path(str(script), run_name='__main__')
shutil.copyfile(ROOT / 'reproduced-data/receipt.json', ROOT / 'result.json')
