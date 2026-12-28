# syntax=docker/dockerfile:1.7
# ConStellaration P2/P3 agent image (CPU-only). One pinned upstream commit
# (proximafusion/constellaration @ 112b20ae) is installed TWICE from the same
# frozen lock: read-only /opt/constellaration-venv for the grader, writable
# /app/.venv for the agent. The task has public internet; the baked stack makes
# the default scientific environment pinned and immediately usable.
FROM python:3.12-slim-bookworm@sha256:d50fb7611f86d04a3b0471b46d7557818d88983fc3136726336b2a4c657aa30b
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1

# Deps are managed by uv. The agent's env lives in a WRITABLE venv at /app/.venv
# (the default uv project env; use `uv run` or `.venv/bin/python`). It is not put
# on the container-wide PATH: co-resident root services must never resolve tools
# through agent-writable directories. The GRADER's twin venv is built off-/app
# with a per-RUN UV_PROJECT_ENVIRONMENT override and made read-only, so the
# agent can't tamper with the toolkit that scores it. The stable uv cache path
# speeds up agent-side `uv add`/resyncs.
ENV UV_PROJECT_ENVIRONMENT=/app/.venv
ENV UV_CACHE_DIR=/opt/uv-cache

# System packages: build-essential + cmake + pkg-config + libnetcdf-dev compile
# the booz_xform sdist (the one lock entry with no wheel; libnetcdf stays for
# its runtime linkage), git backs the frozen git+https constellaration
# dependency in both uv syncs.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git pkg-config \
        libnetcdf-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir uv==0.9.20

# pyyaml for the GRADER: verify.py reads the signed tests/ladder/l*/meta.yaml. In
# shared mode the FINAL verifier runs in THIS (agent) container under system
# python3, so the grader's own deps must live here (the physics stack it scores
# with lives in /opt/constellaration-venv, see below).
RUN python3 -m pip install --no-cache-dir pyyaml==6.0.2

WORKDIR /app

# Manifest first (layer-cache friendly): COPY pyproject.toml + uv.lock, then two
# `uv sync --frozen` passes off the SAME lock (--frozen: install the lock
# verbatim, no re-resolve), so grader and agent import the byte-identical
# pinned stack (constellaration @ 112b20ae, vmecpp 0.5.4).
COPY pyproject.toml /app/pyproject.toml
COPY uv.lock /app/uv.lock

# 1) Grader venv at /opt/constellaration-venv: root-built, then write-protected
#    (a-w) so the agent can read/exec but never patch the scoring stack. Assert
#    the physics pins before sealing;
#    the sync must NOT touch /app/.venv (that's the agent's, built below).
RUN env UV_PROJECT_ENVIRONMENT=/opt/constellaration-venv uv sync --frozen \
    && test ! -e /app/.venv \
    && /opt/constellaration-venv/bin/python -c "import constellaration, vmecpp; \
import importlib.metadata as md; v = md.version('vmecpp'); \
assert v == '0.5.4', f'vmecpp {v} != 0.5.4'; print('[build] grader venv OK: vmecpp', v)" \
    && chmod -R a-w /opt/constellaration-venv \
    && chmod -R a+rX /opt/constellaration-venv

# 2) HF dataset snapshot at /data/constellaration (~610MB of boundary/metrics
#    parquet — seed pool / surrogate fodder), pinned by revision, read-only.
#    huggingface_hub lives in a THROWAWAY venv (it is not a task dependency);
#    the snapshot's own .cache metadata is dropped.
RUN uv venv --python /usr/local/bin/python3 /tmp/hf-dl-venv \
    && uv pip install --python /tmp/hf-dl-venv/bin/python huggingface_hub==0.26.5 \
    && /tmp/hf-dl-venv/bin/python -c "from huggingface_hub import snapshot_download; \
snapshot_download('proxima-fusion/constellaration', repo_type='dataset', \
revision='8da71572eb63ce93e77ce89bec0d7c30b7eba89e', \
allow_patterns=['README.md', 'data/*.parquet'], local_dir='/data/constellaration')" \
    && rm -rf /data/constellaration/.cache /tmp/hf-dl-venv /root/.cache/huggingface \
    && chmod -R a-w /data/constellaration \
    && chmod -R a+rX /data/constellaration

# 3) Pinned upstream source at /opt/constellaration-src, read-only: the agent
#    can browse the exact code it runs (optimization_examples/, problem
#    definitions) immediately. Verify the full pinned tree from a populated
#    checkout, or fetch its exact commit for a task-only build context.
RUN --mount=type=bind,target=/task-source,ro \
    python3 /task-source/build/materialize_upstream.py \
        --source-root /task-source --output /tmp/task-source-output \
    && mv /tmp/task-source-output/constellaration /opt/constellaration-src \
    && rmdir /tmp/task-source-output \
    && test -f /opt/constellaration-src/pyproject.toml \
    && chmod -R a-w /opt/constellaration-src \
    && chmod -R a+rX /opt/constellaration-src

# 4) Agent venv: same frozen lock into the default project env /app/.venv. The
#    agent may resync/repair it mid-run (cache above). This venv is a scientific
#    workbench only; loop-test and the verifier never execute it.
RUN uv sync --frozen \
    && /app/.venv/bin/python -c "import constellaration, vmecpp; \
import importlib.metadata as md; v = md.version('vmecpp'); \
assert v == '0.5.4', f'vmecpp {v} != 0.5.4'; print('[build] agent venv OK: vmecpp', v)" \
    && chmod -R o+rX /app/.venv

# Single canonical candidate artifact plus a public high-fidelity batch helper.
# The rotating-ellipse starter passes the JSON shape gate but scores zero under
# grader-side physics; it demonstrates the format without inflating baseline.
COPY submission.json /app/submission.json
COPY evaluate_boundaries.py /app/evaluate_boundaries.py

# Fixed executable interface plus the editable starter solution: loop-test and
# the final verifier restore the original interface.py bytes, then run
# `interface.py --run`, which imports solve() from the editable solve.py per
# config.yaml and rewrites the canonical /app/submission.json. The
# authoritative scorer still loads its own root-owned handout copy to gate
# the captured artifact.
COPY interface.py /app/interface.py
COPY solve.py /app/solve.py
COPY config.yaml /app/config.yaml

# Build-time sanity check (not a scoring boundary): the validate CLI must
# round-trip the shipped starter artifact on system Python, and the run seam
# (config.yaml -> starter solve() -> canonical bytes) must reproduce it
# byte-for-byte under the grader venv.
RUN /usr/local/bin/python3 -I /app/interface.py /app/submission.json --output /tmp/task_build_check.json \
    && /opt/constellaration-venv/bin/python /app/interface.py --run --output /tmp/task_build_run.json \
    && cmp /tmp/task_build_check.json /tmp/task_build_run.json \
    && /usr/local/bin/python3 -I -c "import json; \
sub = json.load(open('/tmp/task_build_check.json')); \
assert sub['p2_boundary'] is not None, 'starter p2_boundary failed the shape gate'; \
assert len(sub['p3_boundaries']) == 1, 'starter p3_boundaries must hold exactly 1 boundary'; \
print('[build] submission.json starter round-trip + run seam OK')" \
    && rm -f /tmp/task_build_check.json /tmp/task_build_run.json

# --- The Climb co-resident loop-test layer (infra/coresident) -------------
# Harbor builds the agent image with context_dir=environment/, so COPY can only
# see that context. `climb build-image <task_dir>` stages an EPHEMERAL
# _task/ into it just before the build (infra/coresident/ -> _task/coresident/,
# ../tests/ -> _task/grader/); there is no committed _task/. Only the explicit
# per-file COPYs above populate /app, so the grader tree never enters /app.

# 1. The co-resident mechanism + its installer (pinned bubblewrap; the four
#    binaries -> /usr/local/bin; the daemon's socket + log dirs).
COPY _task/coresident/ /opt/task_infra/
RUN  /opt/task_infra/install.sh

# 2. The grader dir: root-owned, 0700, holds this task's tests/ (= _task/grader/).
#    Never bound into the jail; bwrap overlays a tmpfs over it -> structurally absent.
COPY _task/grader/ /opt/task_grader/
RUN  chown -R root:root /opt/task_grader && chmod 700 /opt/task_grader

# 3. Daemon + oracle config. The daemon runs TASK_ORACLE_CMD as root against /app and
#    captures the coarse `scores` map from the last stdout line. The backend
#    (loop_test_cli.py) restores the fixed interface.py, executes it (--run, the
#    one step that runs candidate code, under the read-only grader venv with
#    the ladder-spec solve budget), then captures /app/submission.json into
#    root-private scratch and scores it with the root-owned handout plus the
#    same pinned venv.
ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/usr/local/bin/python3 -I /opt/task_grader/loop_test_cli.py"
# Submit-time snapshots/archive keep the canonical artifact plus the editable
# solution pair that regenerates it. Final scoring runs against the live /app
# files directly; archived copies are not part of the authoritative path.
ENV TASK_SNAPSHOT_PATHS="submission.json solve.py config.yaml"
# Agent-phase read-only jail binds (space-separated; bwrap_launch.sh ro-binds
# each): the baked HF dataset + the grader venv + the pinned source. The /opt
# paths are already visible via the jail's blanket /opt ro-bind — listing them
# keeps the agent-facing inputs explicit (and stable if that blanket changes).
# NEVER a verifier-only path.
ENV TASK_BIND_RO="/data /opt/constellaration-venv /opt/constellaration-src"
# Scoring parallelism: the scorer fans one worker per boundary (<=16) out of
# the task's 48 CPUs, each VMEC++ run pinned to a single OpenMP thread so
# workers don't oversubscribe each other (the agent inherits OMP_NUM_THREADS=1
# too — parallelize with processes, not threads).
ENV TASK_SCORE_WORKERS=16 \
    OMP_NUM_THREADS=1
# Budget arrives as a build arg: `climb build-image` injects it from
# task.toml [budgets].max_tests (single source; the ARG default only covers
# manual docker builds). Same pattern for TASK_ORACLE_TIMEOUT_SEC (from
# [budgets].oracle_timeout_sec) and TASK_AGENT_TIMEOUT_SEC (from [agent].timeout_sec).
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=3600
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

# The loop-test daemon is started by the native [environment.healthcheck] command
# (task_healthcheck.sh), which harbor 0.15.0 runs as root before agent setup; the
# launch wrapper (bwrap_launch.sh) only enters the jail.

ENV UV_CACHE_DIR=/tmp/uv-cache
CMD ["bash"]
