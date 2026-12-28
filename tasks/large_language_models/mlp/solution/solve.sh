#!/bin/bash
# Oracle solver (`harbor run -a oracle`): install the L3 reference submission.
# ladder_mode=precomputed: rung scores come from signed metas; this exercises
# the LIVE agent path — the verifier retrains the declared design from
# scratch under the frozen frame and scores it on the hidden slice.
# The signed seed-1 value is in tests/ladder/l3/meta.yaml. A fresh verifier
# run still has to pass the task's resource and ladder-separation checks.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cp "$HERE/L3/mlp.py" /app/climb/mlp.py
mkdir -p /app/submission
python - "$HERE/L3/DECLARATION.json" <<'PY'
import json, pathlib, sys
decl = json.loads(pathlib.Path(sys.argv[1]).read_text())
pathlib.Path('/app/submission/meta.json').write_text(json.dumps({'config': decl['config']}) + '\n')
PY
echo "[oracle] Frozen delivered L3 installed; the verifier will retrain it from scratch."
