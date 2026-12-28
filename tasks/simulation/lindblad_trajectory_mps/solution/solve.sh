#!/usr/bin/env bash
# Oracle entry (`harbor run -a oracle`): install a reference rung as the
# submission so the standard agent-path verify reproduces it.
#
# Default is L3 (the strongest rung); set TASK_ORACLE_RUNG=L1|L2|L3 to install a
# different one. While any reward-bearing rung in tests/ladder/l*/meta.yaml is
# unsigned the verifier fails closed and every verify run scores reward 0.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${APP_DIR-/app}"
RUNG="${TASK_ORACLE_RUNG:-L3}"

if [ -z "$APP_DIR" ] || [ ! -d "$APP_DIR" ]; then
    printf 'solve.sh: unsafe APP_DIR: %q (expected an existing non-root directory)\n' \
        "$APP_DIR" >&2
    exit 1
fi
if [ "$APP_DIR" -ef / ]; then
    printf 'solve.sh: unsafe APP_DIR: %q (expected an existing non-root directory)\n' \
        "$APP_DIR" >&2
    exit 1
fi

if [ ! -d "$HERE/$RUNG" ]; then
    echo "solve.sh: no such rung: $RUNG (expected L1, L2 or L3)" >&2
    exit 1
fi

mkdir -p -- "$APP_DIR/candidate"
for f in "$HERE/$RUNG"/*.py; do
    f="$(basename "$f")"
    cp -- "$HERE/$RUNG/$f" "$APP_DIR/candidate/$f"
done

config_tmp="$(mktemp --tmpdir="$APP_DIR" .config.yaml.solve.XXXXXX)"
trap 'rm -f -- "$config_tmp"' EXIT
printf '%s\n' 'policy: {}' 'unravelling: {}' 'estimator: {}' > "$config_tmp"
chmod 0644 "$config_tmp"
mv -fT -- "$config_tmp" "$APP_DIR/config.yaml"
trap - EXIT

echo "solve.sh: installed reference rung $RUNG into $APP_DIR/candidate" >&2
