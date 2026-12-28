#!/usr/bin/env bash
set -euo pipefail
solution_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
destination="${1:-/app}"
if (( $# > 1 )); then
    exit 64
fi
python3 -B - "$solution_root/L3" "$destination" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
source, target = map(Path, sys.argv[1:])
manifest = json.loads((source / 'reference_source.json').read_text())
if manifest['protocol'] != 'blind_train_final_v1':
    raise ValueError('wrong reference protocol')
sha = lambda content: hashlib.sha256(content).hexdigest()
if sha((target / 'interface.py').read_bytes()) != manifest['files']['interface.py']:
    raise ValueError('fixed interface differs')
payloads = {}
for name, expected in manifest['files'].items():
    content = (source / ('code.py' if name == 'solution.py' else name)).read_bytes()
    if sha(content) != expected:
        raise ValueError('frozen reference source changed: ' + name)
    payloads[name] = content
for name, content in payloads.items():
    if name != 'interface.py':
        (target / name).write_bytes(content)
PY
