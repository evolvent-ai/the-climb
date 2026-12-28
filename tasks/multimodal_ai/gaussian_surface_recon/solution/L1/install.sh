#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-/app}"
PY="${PY:-/app/.venv/bin/python}"
exec "$PY" "$HERE/../repro/install_reference.py" --reference "$HERE" --target "$TARGET"
