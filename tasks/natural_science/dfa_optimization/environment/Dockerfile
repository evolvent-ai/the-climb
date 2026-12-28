# AGENT image for the semilocal meta-GGA density-functional design task. The agent ships
# metagga_functional.py (+ optional .py sidecars) -- an exchange-correlation kernel evaluated
# on quadrature points. This image is the agent HANDOUT mounted at /app; it BAKES everything
# the solve needs ([internet].agent = true -- the agent may also research + uv add online):
#   * 63 labelled entries + 149 structures -> /app/data   (agent-readable)
# The 146 graded entries, their 287 structures and the measured metric anchors are NOT in the
# agent-visible /app: they are baked grader-only at /opt/task_grader/assets (root:0700,
# bwrap-masked from the jailed agent), the SAME image the shared verifier scores from.
#
# Base = CUDA *-devel*, not -runtime: cupy JIT-compiles kernels at import and needs the CUDA
# headers, which the runtime image does not ship (observed as "Failed to find CUDA headers"
# on every single point). Python 3.11.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl gnupg \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3.11-venv \
        build-essential git \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && rm -rf /var/lib/apt/lists/*

# uv resolves the pinned stack from pyproject.toml + uv.lock into the WRITABLE /app/.venv (uv's
# default project env), so the agent OWNS it and may `uv add` packages mid-run.
# Only the jailed scientific worker starts that interpreter. The trusted parent
# uses system Python with its own small, pinned parsing/numerical dependencies.
RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11 \
    && python3.11 -m pip install --no-cache-dir uv==0.11.6 numpy==1.26.4 pyyaml==6.0.2
ENV UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_CACHE_DIR=/opt/uv-cache \
    VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:${PATH}"

# gpu4pyscf otherwise falls back to plain cupy for tensor contractions.
ENV CUDA_PATH=/usr/local/cuda \
    CUDA_HOME=/usr/local/cuda \
    CUPY_ACCELERATORS=cub,cutensor

WORKDIR /app
# Manifest first (layer-cache friendly): the stack only rebuilds when these change.
COPY pyproject.toml /app/pyproject.toml
COPY uv.lock        /app/uv.lock
# Build the WRITABLE agent venv, then chmod o+rX so a deprivileged worker and the root
# grader can both read/exec it regardless of uid.
RUN uv sync --frozen \
    && test -d /app/.venv \
    && chmod -R o+rX /app/.venv \
    && rm -rf /opt/uv-cache

# The participant jail makes /opt read-only and provides a writable /tmp.
ENV UV_CACHE_DIR=/tmp/uv-cache

# --- Handout (kind = eval_only). The EDITABLE submission is metagga_functional.py (plus any
# .py sidecars it imports). interface.py and dft_protocol.py are the FIXED contract the agent
# may READ but not change -- the verifier restores the originals before scoring, and
# `interface.py selfeval` doubles as the agent's unlimited local self-evaluation, so there is
# no separate proxy. ---
COPY interface.py            /app/interface.py
COPY dft_protocol.py         /app/dft_protocol.py
COPY metagga_functional.py   /app/metagga_functional.py

# --- Visible data, COMMITTED IN-TREE and copied at build. This task's whole payload is 1.4 MB
# (plain-text geometries and reference energies), so the public-HF fetch the multi-GB vision
# tasks use would add a build-time network dependency and a second source of truth for nothing.
# Provenance is pinned by sha256 over the file tree in task.toml [[inputs]]; regeneration recipe
# is scripts/natural_science/dfa_optimization/build_data.py. The visible/hidden split is by MOUNT POINT, not by repository
# secrecy: this pool is world-readable, the graded pool below is root:0700. ---
COPY data/ /app/data/
RUN chmod -R a+rX /app/data

# --- The Climb co-resident loop-test layer (infra/coresident) -------------
# Mid-run black-box feedback in the AGENT's OWN container. With [environment].coresident = true,
# harbor assembles the build context just before the build: environment/ + a FRESH _task/ (repo
# infra/coresident/ -> _task/coresident/, this task's ../tests/ -> _task/grader/), so the COPYs below
# resolve. No committed _task/, no per-task stage.sh -- tests/ is read fresh at build. The daemon is
# started by [environment.healthcheck]; the agent's main process is jailed by the runner's
# --agent-import-path task.harness:Jailed* choice.

# 1. The mechanism + its installer (apt bubblewrap; the four binaries -> /usr/local/bin
#    world-exec; the daemon's socket + log dirs).
COPY _task/coresident/ /opt/task_infra/
RUN  /opt/task_infra/install.sh

# 2. Grader dir: root:0700, holds this task's tests/ (= _task/grader/) -- the grader code, the
#    handout mirror, the ladder config, AND (unlike the vision tasks, whose pools are
#    fetched) the graded 146-entry pool and the measured metric anchors
#    under assets/. bwrap tmpfs-overlays /opt/task_grader -> structurally absent to the jailed agent.
COPY --chown=0:0 _task/grader/ /opt/task_grader/
# The handout mirror is REBUILT here from the same context files that became /app, never trusted
# as committed. It is what step_1 restores over the agent's edits and what step_2 executes, so a
# stale copy means the grader enforces a different contract from the one the agent was handed.
# That is not hypothetical: a committed _handout predating the derivative-gate fix failed a
# correct submission's consistency check and silently applied the 0.80 penalty, while the agent's
# own `interface.py probe` -- running /app's current copy -- reported it consistent. Deriving the
# mirror from the context makes that drift unrepresentable in the image; the `cmp` below turns any
# remaining mismatch into a BUILD failure, and tests/test_dfa_optimization_ladder.py keeps the
# committed copy honest for local runs.
COPY --chown=0:0 interface.py            /opt/task_grader/_handout/interface.py
COPY --chown=0:0 dft_protocol.py         /opt/task_grader/_handout/dft_protocol.py
COPY --chown=0:0 metagga_functional.py   /opt/task_grader/_handout/metagga_functional.py
COPY --chown=0:0 pyproject.toml          /opt/task_grader/_handout/pyproject.toml
COPY --chown=0:0 uv.lock                 /opt/task_grader/_handout/uv.lock
RUN chmod 700 /opt/task_grader \
 && install -m 0644 /opt/task_grader/_handout/interface.py    /opt/interface.py \
 && install -m 0644 /opt/task_grader/_handout/dft_protocol.py /opt/dft_protocol.py \
 && cmp /opt/interface.py    /app/interface.py \
 && cmp /opt/dft_protocol.py /app/dft_protocol.py \
 && cmp /opt/task_grader/_handout/metagga_functional.py /app/metagga_functional.py

# 3. Build-time sanity check. This is the claim the whole ladder rests on: the starter
#    functional routed through the Python injection adapter must reproduce the built-in libxc
#    result, because the signed reference anchors were measured with built-ins and the agent is
#    measured through the adapter. It runs on CPU (no GPU at build time), so it checks the
#    kernel contract and derivative consistency rather than a full SCF; the GPU equivalence is
#    re-checked by the oracle run.
RUN python3 -c "\
import sys; sys.path.insert(0, '/app'); import numpy as np, interface; \
from pathlib import Path; \
k, d4, meta = interface.load_functional(Path('/app')); \
r = interface.probe_kernel(k, xp=np); \
assert r['finite'] and r['consistent'], r; \
print('starter kernel probe OK', r)"

# Daemon + oracle config. The daemon (loop_test_server.py) serves the `loop-test` submit/status budget
# over a UNIX SOCKET (TASK_SOCK); per `submit` it runs TASK_ORACLE_CMD as root and passes through
# ONLY the backend's last {"scores":{...}} stdout line. This task's oracle (loop_test_cli.py) drives
# the SAME scorer the verifier uses (step_3_scorer) in AGENT-ONLY mode over the FULL graded pool
# -- re-running the agent's current metagga_functional.py -- and returns per-data-type mean
# absolute errors plus integrity flags (no benchmark-layer keys; agent-visible-surface rule).
ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/usr/bin/python3 -I /opt/task_grader/loop_test_cli.py" \
    HANDOUT_DIR=/opt/task_grader/_handout \
    ORIG_DIR=/opt/task_grader/assets/hidden \
    ANCHOR_DIR=/opt/task_grader/assets/anchors \
    INTERFACE_PY=/opt/interface.py
# Budget from task.toml [budgets].max_tests (the daemon enforces it in-memory).
# Single-sourced: `climb build-image` injects --build-arg TASK_MAX_TESTS from task.toml
# [budgets].max_tests; the ARG default below covers manual/Modal builds and MUST match task.toml.
ARG TASK_MAX_TESTS=10
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS}
# Same pattern for TASK_AGENT_TIMEOUT_SEC (from [agent].timeout_sec): the deadline of the in-jail
# auto-resume loop.
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}
# Hang backstop: if a single loop-test call wedges, the daemon kills its whole process group after
# this many seconds and returns oracle_timeout. Must stay ABOVE the full-evaluation cap
# ([budgets].infer_wall_sec = 5400): loop_test_cli bails 60 s below this outer cap.
# This leaves 540 s for cleanup and scoring after a full-budget sweep. Injected from task.toml
# [budgets].oracle_timeout_sec; the ARG default must match.
ARG TASK_ORACLE_TIMEOUT_SEC=6000
ENV TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC}
# Submit-time source snapshots (loop_test_server.py): everything the verifier re-runs from /app.
# No data/ or scratch: the evaluation recomputes from source. Blind spots: /app/.venv and
# /app/data are not snapshotted -- wrecking them is not restorable.
ENV TASK_SNAPSHOT_PATHS="*.py"
# Co-resident jail binds (bwrap_launch.sh reads TASK_BIND_RW, bound AFTER the jail's --tmpfs /tmp):
# external CLI agents install node/nvm under HOME, write logs to /logs, and stage home+secrets
# under /tmp. The grader dir /opt/task_grader stays tmpfs-masked regardless.
ENV TASK_BIND_RW="/root /tmp/codex-home /tmp/codex-secrets"

CMD ["bash"]
