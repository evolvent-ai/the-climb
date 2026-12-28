#!/usr/bin/env bash
set -euo pipefail

RUNG="${1:-L3}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$RUNG" in
  L1|L2|L3) ;;
  *) echo "usage: solve.sh [L1|L2|L3]" >&2; exit 2 ;;
esac
python3 -I "$ROOT/reference_bundle.py" install \
  --root "$ROOT" --rung "$RUNG" --destination /app >&2
echo "installed complete $RUNG QCQP reference bundle" >&2
