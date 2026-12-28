# Authoring a task grader (`tests/`) — the no-jail contract

This is the guide for writing a The Climb Bench task's `tests/` tree (the grader:
`verify.py`, `loop_test_cli.py`, and the `pipeline/` it shares). One rule dominates:

> **`tests/` contains NO infra.** No bwrap, no seccomp, no setuid, no namespace
> code, no imports from `/opt/task_infra`. The grader just **runs the agent's code
> and scores it.** (Single sanctioned exception: `verify.py` may importlib-load
> `snapshot_restore.py` from `TASK_INFRA_DIR` — a data-plane fallback to the
> newest submit-time snapshot, not jail code; see §3 item 7.)

## 1. Why that's safe — the wall is elsewhere

The grader handles the held-out data, yet needs no jail of its own, because three
**structural** facts (all provided by infra, none living in `tests/`) keep the
held-out secret:

1. **The agent-side wall.** The `JailedTerminus2` harness
   (`harbor run ... --agent-import-path climb_bench.harness:JailedTerminus2`)
   launches the agent's MAIN process through `bwrap_launch.sh`. The LIVE agent is
   jailed in a
   nested namespace that does not bind `/opt/task_grader`, so the grader tree (and
   the held-out under it) is structurally absent to the agent. This is the **only**
   jail in the system. (Runtime prerequisites for starting this jail on the local
   docker backend — the `--extra-docker-compose infra/docker-compose.local.yaml`
   security_opt override and unprivileged user
   namespaces — are in `README.md`, "How a task opts in", step 5.)
2. **The daemon returns only a coarse score.** `loop_test_server.py` runs the grader
   for `loop-test`, spends the budget, and lets only a clamped `{domain, score}` cross
   back to the agent — every other line the grader prints, and all its stderr, are
   dropped.
3. **The verifier runs after the agent has stopped.** Final scoring happens once
   the agent process is gone, so nothing it produces can be observed by the agent.

Because the wall is on the *agent* side, everything that touches held-out (the
daemon, `loop_test_cli.py`, `verify.py`, the `pipeline/`) lives on the free side and
simply does not need to perceive it. Run + score is enough.

### ro_binds — task data inside the candidate jail

`candidate_exec.command/run/popen` accept `ro_binds: Sequence[str]` for
train_reproduce-style tasks whose jailed rebuild must read mounted task data
(e.g. `/data`): each entry is bound read-only at its own path. The seam is for
AGENT-VISIBLE data only, so it widens no information asymmetry — the candidate
gets a read-only view of bytes the live agent could already read, and the netns
egress contract is untouched (a read-only bind adds no route out).

Entries are chosen by grader code, never by the agent, so the validation is an
assertion on the CALLER rather than a boundary against the candidate: every
entry must be an existing absolute normalized directory, and grader-private /
runtime-control trees (`/opt/task_grader`, `/opt/task_infra`, `/hidden`, `/run/task`,
`/var/lib/task`, `/logs`, ...) raise `ValueError`, symlink targets included.
Passing one is a caller bug, and a silent one if it were honoured — a leaked
held-out tree scores normally while being memorizable — so the call refuses
instead of mounting.

The overlap test runs in BOTH directions, because a bind carries the whole
subtree: `/run` delivers the 0666 loop-test socket exactly as naming `/run/task`
would, `/var` delivers the snapshot store and `/var/log`, and `/opt` defeats the
structural `/opt` mask. So an ANCESTOR of a denied path is refused as well as a
descendant, and the check runs on the unresolved path and its `realpath` alike
(`abspath` preserves a POSIX leading `//`, which a literal prefix test on one
spelling would miss). What remains permitted is a task-data tree that overlaps
nothing private — the intended `/data`.

Two limits worth stating rather than implying. The check is not race-safe: it is
an assertion on cooperating grader code, not a defence against a caller who
rewrites the path after validation. And read-only bounds writes, not kinds — a
FIFO or unix socket inside a permitted tree stays usable, so the tree should
hold ordinary data files.

## 2. What `tests/` actually does

The same pipeline backs both entrypoints; only the **output granularity** differs:

| File | Role |
|---|---|
| `pipeline/step_1_submission.py` | Prepare the submission: copy the agent's source, restore the fixed public files (e.g. `interface.py`) from the handout. |
| `pipeline/step_2_runner.py` | **Re-run** the agent's code in a plain `subprocess` under the scoring venv (`TASK_PREBUILT_VENV`, unset → the agent's `/app/.venv`). Returns the raw output. No jail. |
| `pipeline/step_3_scorer.py` | Score the output against the held-out. |
| `verify.py` | Final verifier: runs the pipeline, returns the **real** score. |
| `loop_test_cli.py` | loop-test backend the daemon calls: runs the **same** pipeline, prints **one coarse** `{"scores":{<domain>:<v>}}` line or the fixed failure record described in [the runtime contract](README.md#per-task-oracle-contract). |

`verify.py` and `loop_test_cli.py` are the same machine with a different last step.

## 3. Author checklist

1. **Re-run, don't trust.** Always re-run the agent's code on fresh/held-out input
   (Design-B, anti-memorization); never score a submitted artifact (checkpoint,
   solution file) directly.
2. **Data placement, not jailing.** Keep the answer key and any regeneration seed
   out of the directory/env the re-run can read — that, not a sandbox, is what
   stops the re-run from reading its own answers. (The retired QSTP runner stripped
   `parameters.seed` from the on-disk instance copy handed to `solve()`; the
   scorer recomputes from its own in-memory copy.)
3. **Coarse only from `loop-test`.** `loop_test_cli.py` prints exactly one coarse
   `{"scores":{...}}` line at domain granularity, or an allowlisted
   `{"ok":false,"error":"CODE"}` failure record and a nonzero exit — never
   per-instance data, labels, raw bytes, or the benchmark identity. Use the
   [runtime contract](README.md#per-task-oracle-contract) for code meanings;
   scientific zero scores and task-declared finite sentinels remain scores.
4. **Offline by construction.** Set `HF_*_OFFLINE` / equivalents in the re-run's
   child env and resolve everything from local data / checkpoints. Scoring must
   not need the network — do not rely on a seal to enforce it.
5. **Restore fixed files before scoring.** Any public fixed file (`interface.py`)
   is restored from the handout in `step_1`, so agent edits to it cannot move the
   score.
6. **Never surface a held-out path to the agent.** The held-out lives at
   `/opt/task_grader` (root, `0700`), invisible to the jailed agent. Keep it there;
   never echo its path or contents through the coarse channel.
7. **Snapshot fallback is runnability-gated, never score-gated.** A task that
   opts in (`TASK_SNAPSHOT_PATHS` in its Dockerfile) may call infra's
   `snapshot_restore.restore_latest()` from `verify.py` — but only after its
   runnability gate failed on `/app`. The boundary and its rationale are
   canonically stated in `snapshot_restore.py`'s docstring.

## 4. Why every task looks the same

The machinery is uniform **infra**: the daemon, the agent wall, the image build
(`climb build-image` stages `infra/coresident/` + `tests/` as
`_task/{coresident,grader}` in the docker build context; `--push` pins the digest
into task.toml `[environment].docker_image`). Only
the task's *pipeline* — how to run the agent's code and how to score it — differs.
So across tasks the grader shape is identical and `tests/` imports nothing from
`/opt/task_infra`. A new task copies the structure and fills in `step_1/2/3`,
`verify.py`, and `loop_test_cli.py` for its own run-and-score logic.

## 5. History (what changed, and why there's no jail here)

Earlier revisions wrapped the grader's re-run in a **verifier-side jail**
(`sealed_run`: a `bwrap --unshare-net` / seccomp / setuid-`nobody` package the
graders imported). That was hardening against a *hostile submission* trying to
exfiltrate the held-out. For **honest evaluation** — the agent writes code blind to
the held-out, then we re-run and score it — that jail buys nothing the three
structural facts in §1 don't already provide, so it was removed. The single
remaining jail is the agent-side wall (`bwrap_launch.sh`), which is infra and never
appears in `tests/`. If a future task genuinely must defend against adversarial
submissions, add that defense as **infra** (a launch wrapper / daemon policy), not
as jail code inside the grader.
