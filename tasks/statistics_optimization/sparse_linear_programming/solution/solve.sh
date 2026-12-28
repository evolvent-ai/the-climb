#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
from pathlib import Path
import shutil
import sys
sys.path.insert(0, "/opt/task_infra")
from metadata import load_metadata

reference = Path('/solution/L3')
metadata = load_metadata(Path('/opt/task_grader/ladder/l3/meta.yaml'))
if not metadata['score']['eligible']:
    raise SystemExit('L3 has not passed independent scientific confirmation')
destination = Path('/app/source')
if destination.exists():
    shutil.rmtree(destination)
shutil.copytree(reference / 'source', destination)
PY
