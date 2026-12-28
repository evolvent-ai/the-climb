"""In-trial auto-resume: the bash loop that keeps a crashed agent CLI going.

harness.py uploads the script generated here to the container and launches it
as the jailed main command. The loop runs the CLI once. A normal exit (rc 0)
means the agent finished on purpose and is always respected: the loop exits 0.
After an abnormal exit (API drop, OOM) the loop continues the CLI's own
conversation, because one crash must not scrap a 12h trial (harbor's retry
re-runs the whole trial from zero).

Both the script (RESUME_SCRIPT) and the prompt of a resume segment
(RESUME_PROMPT) travel as files rather than as command arguments, so that no
prompt text sits in any process's argv: an agent running
``pkill -f <substring of the task text>`` killed its own harness that way
(muon-codex, 2026-09-01, exit 143).

This module stays harbor-free so the generated bash is unit-testable outside
harbor's venv.
"""
from __future__ import annotations

import shlex

#: A FIRST segment dying faster than this is systemic (bad auth, missing
#: CLI); resuming would just spin. Later segments get resumed regardless —
#: a fast death there is usually a server-side blip, not a broken setup.
MIN_RUNTIME_SEC = 10
#: Hard cap on resume segments per trial.
MAX_RESUMES = 20
#: Stop this long before the agent timeout so no segment survives into the
#: verifier phase.
DEADLINE_MARGIN_SEC = 60
#: Wait before resuming after a fast-dying resume segment, so a few minutes
#: of provider 5xx cannot burn the whole MAX_RESUMES budget.
BACKOFF_SEC = 30
#: Where harness.py uploads the generated script.
RESUME_SCRIPT = "/logs/agent/task-resume.sh"
#: Written by the loop before every resume segment; the resume command reads
#: it on stdin (codex: ``codex exec resume --last ... -- - <RESUME_PROMPT``).
RESUME_PROMPT = "/logs/agent/task-resume-prompt.md"
#: Prefix of the line emitted when the loop stops at the deadline.
#: harness.py builds its ERROR_PATTERNS regex from this constant, and the
#: tests assert the generated bash emits it, so marker and pattern can't
#: drift apart.
DEADLINE_MARKER = "[task-resume] deadline"


def resume_loop(main_cmd: str, resume_cmd: str) -> str:
    """Bash running ``main_cmd`` once, then ``resume_cmd`` after abnormal exits.

    The deadline comes from $TASK_AGENT_TIMEOUT_SEC (baked into task images by
    ``build-image`` from task.toml [agent].timeout_sec). It is mandatory:
    harbor's agent timeout only cancels the host-side await, never the
    in-container process, so a deadline-less loop would keep reviving the
    agent under the verifier. Without the variable
    we degrade to a single plain run. Each segment runs under coreutils
    ``timeout``, so — unlike stock harbor — no agent process outlives the
    deadline. Task images must not stretch harbor's agent
    timeout (--override-timeout, timeout_multiplier), or the loop would use
    the stale baked deadline. The deadline is judged only by the wall clock
    at the top of the loop — never by a segment's exit code, since SIGKILL
    rc 137 is indistinguishable from an OOM kill, which must be resumed.

    A normal exit (rc 0) ends the loop; a crash is resumed under the
    MIN_RUNTIME_SEC / MAX_RESUMES / BACKOFF_SEC rules. Before every resume
    segment the loop writes RESUME_PROMPT — the time left in hours and
    minutes and, when the loop-test daemon answers, the remaining ``loop-test``
    calls; ``resume_cmd`` is expected to read that file on stdin.

    The ``[task-resume] deadline`` marker is matched by harness.py's
    ERROR_PATTERNS to surface the exit as an agent timeout. Markers go to
    stderr (harbor only buffers exec output in memory) and are also appended,
    timestamped, to ``/logs/agent/task-resume.log`` — the durable resume
    history of the trial.

    ``set -o pipefail`` inside each segment is load-bearing: harbor sets
    pipefail only on the outer docker-exec bash, so in a nested bash the
    agent command's trailing ``| tee`` swallows the CLI's exit code
    (verified: ``bash -c "set -o pipefail; bash -c 'exit 3 | tee /dev/null'"``
    returns 0) and no failure would ever reach this loop.
    """
    seg0 = shlex.quote(f"set -o pipefail; {main_cmd}")
    seg_n = shlex.quote(f"set -o pipefail; {resume_cmd}")
    return f"""\
if [ -z "${{TASK_AGENT_TIMEOUT_SEC:-}}" ]; then
  set -o pipefail
  {main_cmd}
  exit $?
fi
deadline=$(( $(date +%s) + TASK_AGENT_TIMEOUT_SEC - {DEADLINE_MARGIN_SEC} ))
note() {{
  echo "[task-resume] $*" >&2
  [ -d /logs/agent ] && echo "$(date -Is) [task-resume] $*" >> /logs/agent/task-resume.log
}}
resume_prompt() {{  # $1: seconds left. The loop-test clause appears only when the daemon answers.
  local h=$(( $1 / 3600 )) m=$(( $1 % 3600 / 60 )) tests
  tests=$(loop-test status 2>/dev/null | sed -n 's/.*"tests_left": *\\([0-9]*\\).*/\\1/p')
  echo "The session continues after an interruption: ${{h}}h ${{m}}m of the time budget remain${{tests:+ and $tests loop-test calls are left}}. Pick up where you left off." > {RESUME_PROMPT}
}}
seg=0
cmd={seg0}
while :; do
  left=$(( deadline - $(date +%s) ))
  if [ "$left" -le 0 ]; then
    note "deadline reached; stopping"
    exit 124
  fi
  t0=$(date +%s)
  timeout -k 30 "$left" bash -c "$cmd"
  rc=$?
  ran=$(( $(date +%s) - t0 ))
  left=$(( deadline - $(date +%s) ))
  note "segment $seg rc=$rc runtime=${{ran}}s left=${{left}}s"
  if [ "$rc" -eq 0 ]; then exit 0; fi
  if [ "$seg" -eq 0 ] && [ "$ran" -lt {MIN_RUNTIME_SEC} ]; then
    note "first segment died in ${{ran}}s, looks systemic; not resuming"
    exit "$rc"
  fi
  if [ "$seg" -ge {MAX_RESUMES} ]; then
    note "resume budget exhausted; stopping"
    exit "$rc"
  fi
  if [ "$ran" -lt {MIN_RUNTIME_SEC} ]; then sleep {BACKOFF_SEC}; fi
  resume_prompt "$left"
  seg=$(( seg + 1 ))
  cmd={seg_n}
done
"""
