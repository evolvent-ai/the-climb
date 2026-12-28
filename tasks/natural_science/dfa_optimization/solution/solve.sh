#!/usr/bin/env bash
# Install the calibrated L3 reference for a scoring-path reproduction.
# Its measured score and source signature are recorded in tests/ladder/l3/meta.yaml.
# A missing candidate must fail this check; silently substituting the starter would
# turn a broken reproduction into the starter's legitimate zero score.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="${APP_DIR:-/app}"

cp "$HERE/L3"/*.py "$APP/"
echo "oracle: installed $HERE/L3/*.py into $APP"
cd "$APP"
python interface.py probe
