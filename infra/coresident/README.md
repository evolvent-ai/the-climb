# Co-resident black-box feedback (`loop-test`)

Task-agnostic implementation of the co-resident execution model.
Inside **one** Harbor/Modal sandbox holding **one** GPU
lease, two nested layers coexist:

- **OUTER** (root): holds the grader + hidden data in `/opt/task_grader`
  (`root:700`), runs a feedback daemon that executes the per-task oracle on the
  **same GPU**, and owns the `max_tests` budget.
- **INNER** (the agent): jailed by bubblewrap, **root inside its own user
  namespace** (uid 0 mapped to the outer unprivileged uid). It cannot see the
  grader dir but can call `loop-test` to get a coarse `scores` map or a fixed
  public failure code back.

The agent-facing command is **`loop-test`**. It accepts `submit` (the default),
`status`, `cancel`, and the verifier control action `drain`.

## Files

| File | Layer | Role |
|---|---|---|
| `loop_test_server.py` | OUTER (root daemon) | unix-socket service: `submit` / `cancel` / `status`; runs the per-task `TASK_ORACLE_CMD` backend as root in a fresh process group; holds the in-daemon budget; returns coarse scores or fixed failure codes. With `TASK_SNAPSHOT_PATHS` set, archives those `/app` paths before each `submit`'s oracle run (see "Submit-time source snapshots"). |
| `reporting/public_rejections_v1.py` | OUTER (LA/Spec opt-in) | reuses the shared daemon's execution and control paths; also returns bounded, published hard-limit codes through the existing `error` field (see below). |
| `snapshot_restore.py` | OUTER (verifier-side) | fallback helper: extracts the newest submit-time snapshot into a temp dir for a task's `verify.py` whose runnability gate failed on `/app` (boundary — runnability, never score — canonically stated in its docstring). Loaded from `/opt/task_infra` (`TASK_INFRA_DIR`); absent → no fallback. |
| `candidate_exec.py` | OUTER (verifier-side) | runs candidate code as uid/gid 65534 in an egress-free bubblewrap namespace (private loopback only — intra-candidate 127.0.0.1 works, no route out) with read-only source, venv, and models; only its output directory is writable. Batch (`run()`) and interactive (`popen()`) entry points. Loaded from `/opt/task_infra` by task runners. |
| `candidate_exec_v2.py` | OUTER (explicit task opt-in) | stateless-task variant with private POSIX IPC mounts and optional denial of System V IPC and POSIX message queues. Conditional-independence testing installs it as `/opt/task_infra/candidate_exec.py` and calls `run(disable_persistent_ipc=True)`. Its release source identity must match the qualified runtime record. Other tasks use the default executor. |
| `loop_test.py` | INNER (client, installed as `loop-test`) | thin client on the jail's PATH; sends one request, prints the coarse JSON, exits nonzero on error/budget. Carries no secret. |
| `bwrap_launch.sh` | agent jail wrapper | `bwrap_launch.sh <cmd…>` — exec `cmd` in the root-inner agent jail. The `JailedTerminus2` harness (`--agent-import-path climb_bench.harness:JailedTerminus2`) launches the agent's MAIN process through it. |
| `healthcheck.sh` | OUTER entrypoint | `[environment].healthcheck` target: starts the daemon (nohup) and blocks until the socket exists. |
| `install.sh` | build helper | run once from the task Dockerfile (`RUN /opt/task_infra/install.sh`): installs `bubblewrap` and `setpriv`, installs the four command-line components in `/usr/local/bin`, creates the daemon's socket/log dirs, and writes the `/etc/profile.d/zz-task-venv.sh` venv-restoration snippet. |

## Protocol

Newline-delimited JSON over the unix socket (`TASK_SOCK`, default
`/run/task/loop-test.sock`). One request, one response.

| Request | Response (ok) | Response (refused) |
|---|---|---|
| `{"action":"submit"}` | `{"ok":true,"scores":{<domain>:<num>,..},"tests_left":N}` | `{"ok":false,"error":"budget_exhausted","tests_left":0}` |
| `{"action":"cancel"}` | `{"ok":true,"cancelled":true|false}` | — |
| `{"action":"status"}` | `{"ok":true,"tests_left":N,"running":bool,"draining":bool}` plus, while a submit is in flight, `"elapsed_sec":S` — wall time only, never which case the oracle is on. The client prints these as one human line on stderr. | — |

Defensive by construction: strict action allowlist (no eval), request size
capped at 64 KiB, no client-supplied PID is ever accepted, and `cancel` kills
**only** the process group spawned for the in-flight `submit`. The budget lives
**only** in the daemon — never a file in `/app`. The budget is spent up front per
`submit` attempt, so a crash or `cancel` still counts (no free retries). The
shared daemon returns a sanitized per-domain `scores` map (**finite** values pass through
unclamped — error-style metrics read far above 1 and correlation-style metrics
can be negative; what may appear in the map is the task backend's contract — at
most 16 domains, keys capped at 64 chars) or a fixed `error` code. All other
keys the oracle prints and all of its stderr are dropped.

## Per-task oracle contract

The daemon calls `TASK_ORACLE_CMD` (default `python3 ${TASK_TESTS_DIR}/loop_test_cli.py`)
as root with `APP_DIR`/`TASK_APP_DIR` and `TESTS_DIR`/`TASK_TESTS_DIR` set, and
captures the **last recognized** stdout record. On success the backend prints
one coarse-scores JSON line (`{"scores":{<domain>:<num>,..}}`) and exits 0.
A completed scientific evaluation may legitimately return zero, a negative
metric, a metric greater than 1, or a task-declared finite failure sentinel.
Those values remain scores.

When evaluation fails to produce its declared result, the backend prints one
`{"ok":false,"error":"CODE"}` line without scores and exits 1. Its public code
is selected from this fixed allowlist:

| Code | Meaning |
| --- | --- |
| `evaluation_failed` | An exception or missing/nonfinite declared metric without a more specific proven classification. This does not assign infrastructure or candidate blame. |
| `evaluation_timeout` | A typed internal evaluator deadline or timeout. |
| `invalid_submission` | A proven input/schema rejection outside the task's existing completed-metric contract. |

Raw exception text, paths and evaluation details stay on protected stderr or
private receipts. Anything on stderr is logged outer-side and never returned.
An exact boolean `ok:false` with an unknown or malformed code becomes the fixed
`oracle_failed` error; scores attached to that object are ignored. An explicit
failure after an earlier score replaces it. Later recognized records retain
the same ordering rule.

The daemon's own timeout returns `oracle_timeout` and takes precedence over
stdout. A negative subprocess exit returns `cancelled`; this existing signal
classification also includes a backend's own fatal signal, so it does not
establish that the agent requested cancellation. A positive nonzero exit can
return a recognized failure code but can never return score success; otherwise
it returns `oracle_failed`. Failure to start the backend also returns
`oracle_failed`. An exit-zero backend without a recognized record returns
`oracle_no_output`. Every admitted attempt retains its upfront call charge.

Linear Attention and Speculative Decoding select the versioned reporting
entrypoint at `/opt/task_infra/reporting/public_rejections_v1.py` through
`TASK_SERVER`, with `TASK_PUBLIC_REJECTION_TASK` fixed to the task name in its
Dockerfile. They may also emit a nonempty score map containing only JSON
`null` values and a public rejection code, for example
`{"scores":{"bpb_test":null},"reason":"step_time"}`. The response is
`{"ok":false,"error":"step_time","tests_left":N}`: no score, a nonzero client
exit, and the same upfront call charge. Timeout and cancellation take precedence.

The allowed Linear Attention codes are `backbone_config`, `backbone_hash`,
`budget`, `causality`, `infer_wall`, `n_layer`, `params`, `state_contract`,
`step_time`, and `train_wall`. The allowed Speculative Decoding codes are
`budget`, `eval_wall`, `frozen_hash`, `params`, `shape_contract`, and `step_time`.
The last recognized score, shared failure or rejection line wins. Unknown or malformed reasons,
empty score maps and invalid score values do not form a rejection; they retain
the shared parser's invalid-line behavior. Finite scores retain the shared
sanitizer's existing semantics. All other keys and all stderr remain private.
The adapter also accepts the shared failure records above. Other tasks select
the shared daemon.

### Invariant: the grader runs the agent's OWN already-built venv (no root-side re-sync)

Both the oracle backend (`TASK_ORACLE_CMD`) and the **shared-mode verifier** run as
**root, in the agent's OWN container** (the verifier via
`environment_mode = "shared"`, not a separate sandbox), against `/app`
(agent-controlled). The dangerous operation to avoid is a root-side
`uv sync` of `/app`'s `pyproject.toml`/`uv.lock`: that is an RCE-to-root vector —
a hostile manifest can run arbitrary build/install code as root, which could read
`/opt/task_grader` (root-readable even at `chmod 700`), copy the hidden answers into
`/app`, and let the agent read them back, defeating grader non-presence.

The current model never re-syncs a manifest at grade time **because there is
nothing to re-sync**: the agent already owns a writable venv at `/app/.venv`, and
both the oracle and the verifier re-run the agent's code **directly against that
same `/app/.venv`** — same container, zero copy, no second/grader venv, no
manifest rebuild. There is no separate baked "grader venv" kept in reserve; the
one venv is the agent's. (The infra provides this mechanism task-agnostically.
Open-dependency tasks seed `/app/.venv` once with `uv sync --frozen`
at image-build time and then let the agent `uv add` into it mid-run, solve-time
internet on; a fixed-dependency task may instead sync once at build time and
never change it. The infra does not care which.) Two concrete defenses implement
the non-presence guarantee:

- **No runtime re-sync.** Nothing rebuilds or re-syncs the candidate venv at
  grade time. Candidate-code tasks load that environment inside the shared
  candidate executor. Trusted oracle/verifier code uses a grader-owned
  interpreter; interpreter liveness checks belong inside the candidate boundary.
- **Candidate re-run jail.** A task runner may load `candidate_exec.py` from
  `/opt/task_infra` to re-run agent-controlled code after the agent stops. That helper
  drops to uid/gid 65534 and enters an egress-free bubblewrap namespace — its
  private loopback is UP and its UTS hostname is pinned to `localhost`, so
  multi-rank candidates can rendezvous on 127.0.0.1 (torch elastic's dynamic
  rendezvous advertises `getfqdn()`, not the rdzv endpoint — an inherited outer
  hostname stalls it for 300 s, issue #92), but there is no other interface and
  no route out — with read-only source, venv, and models; only the output
  directory is writable. Two entry points share that jail: `run()` (batch-style
  — `stdin=DEVNULL`, the output dir staged and copied back on success) and
  `popen()` (interactive — the worker's stdio stays wired to the caller for
  parent-driven counted-RPC protocols, the exchange dir is bound live at
  `/output`, and the caller owns deadline/kill; see the `popen()` docstring for
  the exchange-dir ownership contract). The agent-side `bwrap_launch.sh` jail
  remains the wall around the LIVE agent.

> Note: because grading runs the agent's own already-built `/app/.venv`, a task
> that bans a class of imports cannot rely on the venv's *absence* to enforce that
> ban — the agent built the venv. Such a ban needs explicit enforcement (an
> AST/import check in the scored path), not venv-absence. See the per-task
> `TASK_ISSUES.md` where a task documents this.

## Submit-time source snapshots (verifier fault-tolerance)

The agent can be killed mid-edit (agent timeout) while `/app` is broken, and
the shared-mode verifier scores `/app` in place — so every `loop-test submit` is
treated as the agent's own declaration "this version runs" and frozen: before
running the oracle, the daemon tars the `TASK_SNAPSHOT_PATHS` entries (relative
to `TASK_APP_DIR`, glob patterns allowed) into `TASK_SNAPSHOT_DIR` as
`submit-NNNN.tar` (NNNN = submit ordinal, resumed across daemon restarts),
atomically swapping a `latest.tar` symlink to the newest. All snapshots are
kept — KB-scale source, bounded by hard per-archive caps
(`SNAPSHOT_MAX_MEMBERS`/`_BYTES` in `loop_test_server.py`; over cap ⇒ that
snapshot is skipped). The dir sits outside the jail's binds, so the agent
cannot rewrite history. Snapshots are best-effort: any failure is logged and
never affects the submit itself. Escapes cannot ride in: `..`/absolute entries
are dropped, missing paths skipped, and every archived member must
realpath-resolve inside `/app` (symlinks to elsewhere are dropped; in-app
symlinks are stored as links, never dereferenced).

On the verifier side, `snapshot_restore.restore_latest()` extracts the newest
snapshot into a temp dir, called only after the task's runnability gate failed
on `/app` — runnability, never score (the boundary and its rationale live in
`snapshot_restore.py`'s docstring). The restore side extracts only regular
files and dirs — symlink members are dropped, so a tree that needs its in-app
symlinks will simply fail the runnability gate. Unset `TASK_SNAPSHOT_PATHS` ⇒ no
snapshots, no fallback, zero behavior change.

## Build / publish / run

`install.sh` builds bubblewrap 0.12.0 from its SHA256-checked upstream release,
retaining the `openat2` fallback required by Modal's gVisor. It installs a held
local `bubblewrap` package at `/usr/bin/bwrap`; later apt operations preserve
that build. Compilation and removal of newly added build dependencies happen
in the same Dockerfile `RUN`, preserving tools already present in the base
image. Version, checksum and build options are owned by `install.sh`.

- **Install**: `uv tool install harbor --with climb-bench`.
- **Build the task image**: `climb build-image <task_dir>` stages the
  task's `environment/` plus a fresh `_task/` (this dir → `_task/coresident/`, the
  task's `tests/` → `_task/grader/`) into a temp docker build context and runs
  `docker build`. No `_task/` is ever committed.
- **Publish + pin**: `climb build-image <task_dir> --push` pushes the
  image and writes its digest into the task.toml `[environment].docker_image`
  field — harbor 0.25.0 (docker and modal backends alike) pulls a pinned image
  instead of building.
- **Run (jailed)**:
  `harbor run -p <task_dir> --agent-import-path climb_bench.harness:JailedTerminus2 -m <model> --env modal|docker`
  (likewise `JailedCodex`, `JailedClaudeCode`, `JailedKimiCli`).
  On the local docker backend this requires the repo-level
  `--extra-docker-compose infra/docker-compose.local.yaml` security_opt
  override and a host kernel that allows unprivileged user namespaces (see
  "How a task opts in", step 5); Modal needs neither.
- **Run (unjailed)**: plain `--agent terminus-2` without climb
  installed also works — same task, but the agent's main process is not behind
  the bwrap mask. Weak-isolation semantics are unchanged either way (see
  Caveats).

## How a task opts in

1. **Dockerfile** — add the co-resident layer to the task's
   `environment/Dockerfile`: `COPY _task/coresident/` to `/opt/task_infra/` then
   `RUN /opt/task_infra/install.sh` (installs `bubblewrap` and `setpriv`, the four
   command-line components in `/usr/local/bin`, the socket/log dirs, and the
   profile.d venv-restoration snippet), `COPY _task/grader/` to
   `/opt/task_grader` (root, `0700`), and set the `TASK_*` env (`TASK_MAX_TESTS` is
   NOT hand-written: declare `ARG TASK_MAX_TESTS` and ENV it through —
   `climb build-image` injects the value from `task.toml`
   `[budgets].max_tests`). You do NOT commit `_task/`:
   `climb build-image <task_dir>` assembles an ephemeral build context
   = `environment/` + a fresh `_task/` just before `docker build`, so the
   `COPY _task/...` lines resolve. CI/maintainers publish with `--push` and pin
   the digest into `[environment].docker_image`; while unpinned, harbor builds
   from `environment/` itself, which needs `_task/` staged into the context (run
   `build-image` first, or stage it by hand for local authoring iteration). The
   canonical, working example is
   `tasks/simulation/constellaration/environment/Dockerfile`
   (§"co-resident loop-test layer") — copy from a real task, not a template.
   To opt in to submit-time snapshots, also `ENV TASK_SNAPSHOT_PATHS="..."` —
   exactly the `/app` source files the task's verifier re-run reads (globs ok;
   never models/data).

2. **`task.toml`** — point the healthcheck at the daemon launcher. Harbor's
   `[environment].healthcheck` is a `HealthcheckConfig` **table** (not a bare
   string). This block is LOAD-BEARING: harbor 0.25.0 runs `command`
   (task_healthcheck.sh) as root during trial `_prepare()`, BEFORE agent setup,
   and all retries must pass first — so it is the authoritative starter of the
   daemon (it launches loop_test_server.py and blocks until the socket is up).
   The launch wrapper (bwrap_launch.sh) does not start it; it only enters the
   bwrap jail.

   ```toml
   [environment.healthcheck]
   command = "/usr/local/bin/task_healthcheck.sh"
   interval_sec = 5
   timeout_sec = 90          # daemon binds its unix socket well within this
   start_period_sec = 5
   retries = 3
   ```

   The launcher is idempotent (exits 0 immediately if the socket already
   exists), so the repeated checks are safe.

   Network policy is mechanism, not declaration (`[internet]` retired
   2026-07-30). task.toml carries only the three `network_mode = "public"`
   keys: agent phase, co-resident loop-test, and the shared verifier all live in
   the same public container (Modal cannot flip a running container offline).
   The scored candidate re-run is offline by construction instead: every
   candidate-code task routes it through `candidate_exec.py` in this
   directory — fresh user+net namespace pair (shim-created, issue #68) whose
   only interface is a private loopback the shim brings UP, hostname pinned
   to `localhost` (so same-candidate ranks can rendezvous on 127.0.0.1, even
   via elastic's `getfqdn()`-advertised bootstrap address, issue #92; no other
   interface, no route, no egress), read-only artifact tree, `/output` staging
   seam, credential-scrubbed env. `HF_*_OFFLINE` and baked caches remain
   defense in depth.

3. **Agent landing in the jail** — run with the jailed harness:
   `harbor run ... --agent-import-path climb_bench.harness:JailedTerminus2`.
   The harness launches the agent's MAIN process through `bwrap_launch.sh`
   (terminus pane = `bwrap_launch.sh bash --login`), so the agent runs inside
   the jail with `loop-test` on its PATH. Jailing is the **runner's** choice, not a
   task.toml declaration — plain `--agent terminus-2` runs the same task
   without the bwrap mask. For codex, also
   expose `loop-test` as an MCP stdio tool (it shells out to the same client or
   speaks the socket protocol directly).

4. **`instruction.md`** — tell the agent:
   - the feedback command is **`loop-test`** (`loop-test submit` / `cancel` /
     `status`), rate-limited by `max_tests`;
   - it returns a coarse `scores` map (one number per domain) or a fixed failure
     code, never raw data / labels / the
     benchmark identity, and **never sets the final score** (the **shared-mode
     verifier** does, re-running the agent's code against `/app/.venv` in the same
     container after the agent stops);
   - GPU co-residency note: *"`loop-test` runs on the same GPU. You
     will see GPU utilization and memory rise but **no corresponding process** in
     `nvidia-smi`; that is the isolated evaluator and is expected."*

5. **Local-docker compose override** — a jailed run on the local docker backend
   needs the `security_opt` trio (`seccomp=unconfined`, `apparmor=unconfined`,
   `systempaths=unconfined`): Docker's default seccomp/apparmor profiles block
   unprivileged user-namespace creation, and its masked `/proc` paths break
   mounting a fresh procfs under `--unshare-pid` — both needed by
   `bwrap_launch.sh`. Pass the shared repo-level overlay explicitly:
   `--extra-docker-compose infra/docker-compose.local.yaml`. Do NOT put a
   `docker-compose.yaml` inside a task's `environment/` (and never pass the
   overlay to `--env modal`): harbor 0.25.0 treats any compose file as a
   DinD switch on modal, which silently drops GPU passthrough. Modal needs
   no override — its runtime allows the jail as-is. The host kernel must
   also allow unprivileged user namespaces
   (`kernel.unprivileged_userns_clone=1`, `max_user_namespaces > 0`).

## Configuration (env)

| Var | Default | Used by |
|---|---|---|
| `TASK_SOCK` | `/run/task/loop-test.sock` | daemon, client, launcher |
| `TASK_APP_DIR` | `/app` | daemon, launcher |
| `TASK_TESTS_DIR` | `/opt/task_grader` | daemon, launcher (overlay target) |
| `TASK_ORACLE_CMD` | `python3 ${TASK_TESTS_DIR}/loop_test_cli.py` | daemon |
| `TASK_MAX_TESTS` | `10` | daemon |
| `TASK_AGENT_TIMEOUT_SEC` | Dockerfile ARG default; `build-image` injects task.toml `[agent].timeout_sec` | in-jail auto-resume loop (harness.py) — deadline for reviving the agent CLI |
| `TASK_LOG` | `/var/log/loop-test.log` | daemon, healthcheck |
| `TASK_SNAPSHOT_PATHS` | (unset) | daemon — space-separated `TASK_APP_DIR`-relative paths (globs ok) to archive before each `submit`'s oracle run; unset ⇒ no snapshots (see "Submit-time source snapshots"). Set it in the task Dockerfile to opt in. |
| `TASK_SNAPSHOT_DIR` | `/var/lib/task/snapshots` | daemon, verifier fallback (`snapshot_restore.py`) |
| `TASK_INFRA_DIR` | `/opt/task_infra` | task `verify.py` — where to importlib-load `snapshot_restore.py` from |
| `TASK_SERVER` | alongside `healthcheck.sh` | healthcheck |
| `TASK_BIND_RO` | (unset) | launcher — space-separated **agent-phase** input mounts to ro-bind into the jail (e.g. `"/models"`). Harbor mounts a task's `[[inputs]]` outside `/app`; the jail only binds `/app`, so without this a jailed agent cannot see them. NEVER list a verifier-only / held-out path, nor `/var/lib/task` — the snapshot store must stay invisible to the jail. |
| `TASK_BIND_RW` | (unset) | launcher — space-separated paths to bind read-write into the jail (rare). |

## Modal/root

**Requires a Modal/root e2e run to confirm**:
- the grader's `root:700` ownership wall (locally the daemon runs unprivileged;
  the isolation proven locally is the bwrap non-binding, which holds regardless);
- real GPU co-residency, time-sharing, and the `nvidia-smi`-busy-no-process
  signature on gVisor;
- a real agent actually landing in the jail via the `Jailed*` harness, then
  driving `loop-test` end-to-end, and the **shared-mode verifier** running in the
  same container against `/app/.venv`.

## Caveats

- **Weak isolation, on purpose**: one wall = Linux namespaces;
  isolation is structural non-presence, not encryption. Namespaced agent-root
  widens the kernel escape surface; backends differ (Modal/gVisor strongest,
  local runc weakest). The coarse-only `loop-test` response shrinks the blast
  radius if the wall is breached.
- The `/opt/task_grader` exclusion requires `/opt/task_grader` to **exist** under the
  ro-bound `/opt` so the tmpfs mountpoint resolves; the Dockerfile creates it.
- `bwrap_launch.sh` mounts `--tmpfs /tmp` before the `/app` and socket binds, so
  paths under `/tmp` are not masked — keep `/app` and `/run/task` off `/tmp` (they
  are by default).
- Optional seccomp allowlist on the inner jail is not wired here;
  add it to `bwrap_launch.sh` with `--seccomp` if a task wants it.
