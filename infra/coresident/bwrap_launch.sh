#!/usr/bin/env bash
# bwrap_launch.sh <cmd...> — exec <cmd> inside the root-inner co-resident jail
# (uid 0 / gid 0 in a fresh user namespace mapped to the outer unprivileged
# uid: root on a dev box, no authority outside the jail). The Jailed* harness
# (climb_bench.harness) invokes this as the agent's MAIN process. Layer
# roles and how a task opts in: infra/coresident/README.md.
#
# Security model: the grader dir (TASK_TESTS_DIR, default /opt/task_grader) is NOT
# bound and is overlaid by an empty tmpfs -> structurally absent inside the
# jail; /dev/nvidia* bound by glob (Modal may allocate any index); the socket
# dir IS bound so the inner `loop-test` reaches the outer daemon; TASK_BIND_RO /
# TASK_BIND_RW add agent-phase input paths — NEVER a verifier-only path (it
# would leak into the jail).
set -uo pipefail

TASK_TESTS_DIR="${TASK_TESTS_DIR:-/opt/task_grader}"
TASK_APP_DIR="${TASK_APP_DIR:-/app}"
TASK_SOCK="${TASK_SOCK:-/run/task/loop-test.sock}"
TASK_SOCK_DIR="$(dirname "$TASK_SOCK")"

# The outer daemon is already up (started by [environment.healthcheck] before
# agent setup; see healthcheck.sh): this wrapper's ONLY job is the bwrap jail.

# Fallback when invoked with no command (e.g. a manual shell into the jail).
if [ "$#" -eq 0 ]; then
  set -- bash --login
fi

bind_args=()

# Read-only system trees. On merged-/usr systems (/bin -> usr/bin etc.) the
# top-level dirs are SYMLINKS into /usr; bind /usr and recreate the symlink so
# absolute paths like /bin/sh resolve. On split-/usr, ro-bind the real dir.
[ -e /usr ] && bind_args+=(--ro-bind /usr /usr)
for d in /bin /sbin /lib /lib64; do
  if [ -L "$d" ]; then
    bind_args+=(--symlink "$(readlink "$d")" "$d")
  elif [ -e "$d" ]; then
    bind_args+=(--ro-bind "$d" "$d")
  fi
done
[ -e /etc ] && bind_args+=(--ro-bind /etc /etc)

# The grader mask is the security boundary: reject a bad configuration instead
# of silently launching with grader data visible. Production uses
# /opt/task_grader; absolute paths elsewhere remain useful for local smoke tests.
case "$TASK_TESTS_DIR" in
  /*) ;;
  *) printf 'bwrap_launch.sh: TASK_TESTS_DIR must be an absolute path: %s\n' "$TASK_TESTS_DIR" >&2; exit 64 ;;
esac
if [ "$TASK_TESTS_DIR" = / ] || [ ! -d "$TASK_TESTS_DIR" ]; then
  printf 'bwrap_launch.sh: TASK_TESTS_DIR must name an existing directory other than /: %s\n' "$TASK_TESTS_DIR" >&2
  exit 64
fi

# /opt read-only, then tmpfs-overlay the grader dir so it is invisible even
# though /opt is bound (bwrap applies args in order; the later --tmpfs wins).
[ -e /opt ] && bind_args+=(--ro-bind /opt /opt)
bind_args+=(--tmpfs "$TASK_TESTS_DIR")

# Virtual filesystems FIRST, so a later --bind under /tmp is not masked.
# /dev is SHARED from the outer container (--dev-bind), not a fresh devtmpfs
# (--dev): with --dev, bwrap auto-binds the calling tty onto /dev/console
# whenever stdout is a pty (no opt-out), and gVisor kernels (Modal) refuse
# that mount — the jailed terminus tmux pane died instantly there. The outer
# /dev is trial-private and carries the nvidia nodes; isolation rests on the
# grader tmpfs masking, not on /dev.
bind_args+=(--proc /proc --dev-bind /dev /dev --tmpfs /tmp)

# Agent workdir, read-write.
bind_args+=(--bind "$TASK_APP_DIR" "$TASK_APP_DIR")

# Harbor's agent log dir, read-write: the agent's own transcript/recording
# tools (terminus pane asciinema, installed CLIs' tee targets) write under
# /logs/agent from INSIDE the jail. Only /logs/agent is bound — NOT all of
# /logs — so the verifier output dir never enters the agent's writable
# surface (binding /logs would let the agent pre-plant symlinks the root
# verifier later writes through). Older Harbor layouts may not have
# /logs/agent.
[ -e /logs/agent ] && bind_args+=(--bind /logs/agent /logs/agent)

# Optional agent-phase mounts. TASK_BIND_RO / TASK_BIND_RW are space-separated path
# lists configured by the image; each existing path is bound into the jail.
# NEVER list a verifier-only / held-out path.
for p in ${TASK_BIND_RO:-}; do
  [ -e "$p" ] && bind_args+=(--ro-bind "$p" "$p")
done
for p in ${TASK_BIND_RW:-}; do
  [ -e "$p" ] && bind_args+=(--bind "$p" "$p")
done

# Feedback channel: bind the socket dir (not the grader).
[ -e "$TASK_SOCK_DIR" ] && bind_args+=(--bind "$TASK_SOCK_DIR" "$TASK_SOCK_DIR")

# Namespaces + root-inner uid mapping. --die-with-parent ties the sandbox to
# this launcher: when the harness kills the agent main process (this exec'd
# bwrap) or its parent, the kernel SIGKILLs the entire pid namespace, so no
# agent background process survives into the verifier phase (--unshare-pid
# alone only guarantees teardown once the sandbox's own pid 1 exits).
# Deliberately NO "you are jailed" env marker: no reason to hand the agent a
# hint.
bind_args+=(
  --unshare-user --unshare-pid --unshare-uts --unshare-ipc
  --die-with-parent
  --uid 0 --gid 0
  --setenv TASK_SOCK "$TASK_SOCK"
  --setenv TASK_APP_DIR "$TASK_APP_DIR"
  --chdir "$TASK_APP_DIR"
)

exec bwrap "${bind_args[@]}" -- "$@"
