#!/usr/bin/env bash
# Oracle installs the reference source. The standard final verifier performs
# the complete fresh 1255-step training and hidden evaluation itself, using
# its default seed 1. No checkpoint or claimed score is supplied by the oracle.
set -euo pipefail
APP="${APP:-/app}"
SOL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNG="${TASK_RUNG:-L3}"                      # L1 | L2 | L3 (all runnable rungs)
test -d "$SOL/$RUNG" || { echo "no such rung: $SOL/$RUNG" >&2; exit 2; }

rm -rf "$APP/draft_algo"
cp -r "$SOL/$RUNG" "$APP/draft_algo"
rm -f "$APP/draft_algo/SUBMISSION.md"
find "$APP/draft_algo" -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true

printf 'Installed %s source; the verifier will train it from scratch.\n' "$RUNG"
