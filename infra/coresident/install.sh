#!/usr/bin/env bash
#
# The Climb Bench co-resident runtime installer. Run ONCE from a task's
# Dockerfile (`COPY _task/coresident/ /opt/task_infra/` + `RUN /opt/task_infra/install.sh`)
# so each Dockerfile names the mechanism in two lines instead of inlining ~25.
# Produces: bubblewrap and setpriv installed, the four command-line components on
# PATH (from this script's own dir, so the COPY target is not hard-coded), the
# daemon's socket + log dirs, and the /etc/profile.d venv-restore snippet. The TASK_* ENV and the
# grader COPY+chmod stay in the Dockerfile — a RUN cannot express them.
set -euo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. Build the pinned bubblewrap release with its openat2 fallback. Modal's
# gVisor returns ENOSYS for openat2; distribution builds have either broken or
# compiled out this fallback (issue #225). util-linux supplies setpriv.
BWRAP_VERSION=0.12.0
BWRAP_SHA256=9760d007363e3abba7c747489910f9f82d9fca53ba3bd3282e396fa3c97a3314
build_dir="$(mktemp -d)"
trap 'rm -rf "$build_dir"' EXIT

apt-get update
apt-get install -y --no-install-recommends libcap2 util-linux
dpkg-query -W -f='${db:Status-Status} ${binary:Package}\n' \
    | awk '$1 == "installed" {print $2}' | sort > "$build_dir/packages.before"
apt-get install -y --no-install-recommends \
    ca-certificates curl gcc libc6-dev libcap-dev meson ninja-build pkg-config xz-utils
dpkg-query -W -f='${db:Status-Status} ${binary:Package}\n' \
    | awk '$1 == "installed" {print $2}' | sort > "$build_dir/packages.after"

curl -fsSL --retry 3 --connect-timeout 30 --max-time 300 \
    "https://github.com/containers/bubblewrap/releases/download/v${BWRAP_VERSION}/bubblewrap-${BWRAP_VERSION}.tar.xz" \
    -o "$build_dir/source.tar.xz"
echo "$BWRAP_SHA256  $build_dir/source.tar.xz" | sha256sum -c -
mkdir "$build_dir/source"
tar -xJf "$build_dir/source.tar.xz" -C "$build_dir/source" --strip-components=1
CC=/usr/bin/cc CFLAGS='-O2 -fstack-protector-strong -D_FORTIFY_SOURCE=2' \
    LDFLAGS='-Wl,-z,relro,-z,now' /usr/bin/meson setup \
    "$build_dir/build" "$build_dir/source" --buildtype=release -Db_pie=true \
    -Dassume_kernel= -Dman=disabled -Dselinux=disabled \
    -Dbash_completion=disabled -Dzsh_completion=disabled -Dtests=false
/usr/bin/ninja -C "$build_dir/build"

# A local package owns /usr/bin/bwrap, including for graders with a minimal
# PATH. Holding it keeps later apt installs from replacing the pinned build.
mkdir -p "$build_dir/package/DEBIAN"
cat > "$build_dir/package/DEBIAN/control" <<EOF
Package: bubblewrap
Version: ${BWRAP_VERSION}-1task1
Architecture: $(dpkg --print-architecture)
Maintainer: The Climb Bench <noreply@evolvent.ai>
Depends: libc6, libcap2
Description: Bubblewrap with the upstream openat2 fallback for The Climb Bench
EOF
install -Dm755 "$build_dir/build/bwrap" "$build_dir/package/usr/bin/bwrap"
install -Dm644 "$build_dir/source/COPYING" "$build_dir/package/usr/share/doc/bubblewrap/copyright"
dpkg-deb --build "$build_dir/package" "$build_dir/bubblewrap.deb"
dpkg -i "$build_dir/bubblewrap.deb"
apt-mark hold bubblewrap

# Remove only packages added for this build; retain the base image's tools.
comm -13 "$build_dir/packages.before" "$build_dir/packages.after" \
    | xargs -r apt-get purge -y
test "$(/usr/bin/bwrap --version)" = "bubblewrap $BWRAP_VERSION"
command -v setpriv >/dev/null
rm -rf /var/lib/apt/lists/*

# 2. Mechanism binaries -> PATH. The agent's MAIN process is jailed via the
#    Jailed* harness (harbor run --agent-import-path climb_bench.harness:JailedTerminus2),
#    which launches it through /usr/local/bin/bwrap_launch.sh; the daemon is started
#    by [environment.healthcheck] = /usr/local/bin/task_healthcheck.sh.
install -m 0755 "$SELF_DIR/loop_test.py"        /usr/local/bin/loop-test
install -m 0755 "$SELF_DIR/bwrap_launch.sh"     /usr/local/bin/bwrap_launch.sh
install -m 0755 "$SELF_DIR/healthcheck.sh"      /usr/local/bin/task_healthcheck.sh
install -m 0755 "$SELF_DIR/loop_test_server.py" /usr/local/bin/loop_test_server.py

# 3. Runtime dirs for the daemon's unix socket + log.
mkdir -p /run/task && chmod 755 /run/task
touch /var/log/loop-test.log && chmod 644 /var/log/loop-test.log

# 4. Keep the task venv on PATH in LOGIN shells: /etc/profile RESETS PATH (so
#    the very python the grader scores against silently drops off the agent's
#    PATH), but the image's VIRTUAL_ENV env survives — honor it first (covers
#    venvs outside /app/.venv, e.g. model_merge's /opt/model-merge-venv), fall
#    back to /app/.venv. profile.d runs after the reset; the guards keep this a
#    no-op for images without a task venv.
cat > /etc/profile.d/zz-task-venv.sh <<'EOF'  # (zz- so it sorts last in profile.d)
# The Climb Bench: restore the task venv after /etc/profile resets PATH.
if [ -n "${VIRTUAL_ENV:-}" ] && [ -d "$VIRTUAL_ENV/bin" ]; then
    case ":$PATH:" in
        *":$VIRTUAL_ENV/bin:"*) ;;
        *) export PATH="$VIRTUAL_ENV/bin:$PATH" ;;
    esac
elif [ -d /app/.venv/bin ]; then
    export VIRTUAL_ENV=/app/.venv
    case ":$PATH:" in
        *":/app/.venv/bin:"*) ;;
        *) export PATH="/app/.venv/bin:$PATH" ;;
    esac
fi
EOF
chmod 644 /etc/profile.d/zz-task-venv.sh
