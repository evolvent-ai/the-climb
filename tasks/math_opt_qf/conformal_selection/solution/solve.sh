#!/usr/bin/env bash
set -euo pipefail
RUNG="${1:-${TASK_ORACLE_RUNG:-L3}}"
RUNG="${RUNG^^}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$RUNG" in
  L1|L2|L3) ;;
  *) echo "usage: $0 L1|L2|L3" >&2; exit 2 ;;
esac
python3 "$ROOT/reference_bundle.py" "$RUNG" /app
