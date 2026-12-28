#!/usr/bin/env bash
set -euo pipefail
exec /usr/bin/python3 "$(dirname -- "$0")/install_reference.py" --app /app
