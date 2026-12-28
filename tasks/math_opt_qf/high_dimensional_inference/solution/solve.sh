#!/usr/bin/env bash
set -euo pipefail
RUNG="${1:-L3}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "$RUNG" in
  L1|L2|L3) ;;
  *) echo "usage: $0 L1|L2|L3" >&2; exit 2 ;;
esac
cp "$ROOT/$RUNG/candidate.py" /app/candidate.py
