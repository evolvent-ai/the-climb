#!/usr/bin/env bash
set -euo pipefail
RUNG="${TASK_ORACLE_RUNG:-${1:-L3}}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$RUNG" in
  L1|L2|L3) ;;
  *) echo "usage: $0 L1|L2|L3" >&2; exit 2 ;;
esac
python - "$ROOT/$RUNG" <<'PY'
from pathlib import Path
import shutil
import sys
source = Path(sys.argv[1])
for path in sorted(source.iterdir()):
    if path.suffix == '.py' or path.name == 'config.yaml':
        if path.is_symlink() or not path.is_file():
            raise ValueError('Reference files must be regular files')
        shutil.copyfile(path, Path('/app') / path.name)
PY
