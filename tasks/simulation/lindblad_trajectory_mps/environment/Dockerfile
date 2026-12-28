#
# Runtime AGENT image (/app) for the trajectory-MPS task. CPU only.
#
# Two interpreters, deliberately:
#
#   /usr/local/bin/python3   root-owned, agent-unwritable. Runs the GRADER and
#                            its separately staged authoritative WORKER process,
#                            which owns every MPS tensor. numpy/scipy/pyyaml live
#                            here.
#   /app/.venv               the agent's own writable env, built by uv. Only the
#                            POLICY child process runs under it, and a policy can
#                            return nothing but schema-bounded plans.
#
# That split is what makes the task's central claim true: predictions come from
# restored, unmodified worker code, so an exact solve inside a policy has no
# channel to the scorer.
FROM python:3.12-slim@sha256:646fb0bca3dd3ea1bcc6feb72c17ed16eed6e10cffc732fcc1478bd3e7f02d7b
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1

# The agent's env lives in a WRITABLE venv at /app/.venv (uv's default project
# env), so the agent can `uv add` packages mid-run (solve-time internet is on).
ENV UV_PROJECT_ENVIRONMENT=/app/.venv
ENV VIRTUAL_ENV=/app/.venv
ENV TASK_PREBUILT_VENV=/app/.venv
ENV PATH="/app/.venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git procps \
    && rm -rf /var/lib/apt/lists/*

RUN /usr/local/bin/python3 -m pip install --no-cache-dir --break-system-packages \
        uv==0.9.20

# GRADER + WORKER deps in the SYSTEM interpreter: numpy/scipy for the worker and
# the full-density numerical reference solver, pyyaml so verify.py can read the signed
# tests/ladder/l*/meta.yaml. Root-owned on purpose — the agent cannot remove them.
RUN /usr/local/bin/python3 -m pip install --no-cache-dir --break-system-packages \
        numpy==2.5.1 scipy==1.18.0 pyyaml==6.0.2

WORKDIR /app

# Unprivileged id the SCORED run executes candidate code under. The agent's own
# session and dev loop are unaffected -- this uid is used only by the grader,
# which spawns the policy process with it so that candidate code cannot read the
# hidden case document, cannot rewrite the predictions the scorer reads, and
# cannot reach the worker's /proc/<pid>/fd. Without it the policy process shares
# the grader's uid and all three are reachable.
RUN useradd --system --no-create-home --shell /usr/sbin/nologin taskpolicy

# Manifest first (layer-cache friendly), then uv sync to build the writable
# /app/.venv. chmod o+rX so the policy child is executable from the grader path.
COPY pyproject.toml /app/pyproject.toml
COPY uv.lock /app/uv.lock
RUN uv sync --frozen \
    && chmod -R o+rX /app/.venv

# The only fixed public file. TEST/VERIFIER restore it from the handout before
# using the editable config and callback source below.
COPY interface.py /app/interface.py

# EDITABLE submission surface: YAML policy parameters, the three callback
# modules, and any helper modules placed beside them.
COPY config.yaml /app/config.yaml
COPY candidate/ /app/candidate/

# EDITABLE public development simulator copies. The authoritative scored
# simulator comes from grader-owned tests and is separately staged outside
# /app; these files exist only for the agent's visible development loop.
COPY run_panel.py /app/run_panel.py
COPY dev.py /app/dev.py
COPY oqmd/ /app/oqmd/
COPY _task/grader/_handout/oqmd/scientific_domains.json /app/oqmd/scientific_domains.json

# Public development panel: twelve cases disjoint from the hidden panel, with
# two surrogates per group/model key and a full-density numerical reference for
# each. make_dev_panel.py regenerates them.
COPY data/ /app/data/
COPY make_dev_panel.py /app/make_dev_panel.py

# Build-time sanity check for the public interface, editable config, callbacks,
# and optional configure hooks. Not a scoring boundary: the verifier restores
# interface.py and repeats this load from source in the scored sandbox.
RUN /app/.venv/bin/python /app/interface.py --config /app/config.yaml --check

# NO `ENV PYTHONPATH=/app`. /app is agent-writable and the grader runs as root,
# so /app ahead of the stdlib means a planted /app/numpy.py executes as uid 0 at
# import time. Nothing needs it: the fixed interface.py imports candidate from
# its own directory, and run_panel.py / dev.py insert their own directory. The
# grader entrypoints scrub it anyway (tests/test.sh, TASK_ORACLE_CMD below) so the
# boundary does not depend on this line staying absent.
# The interpreter the grader uses for the WORKER (see step_2_runner.py).
ENV TASK_WORKER_PYTHON=/usr/local/bin/python3

# --- The Climb co-resident loop-test layer (infra/coresident) -------------
# Harbor builds the AGENT image with context_dir=environment/, so this Dockerfile
# can only COPY from inside that context. `climb build-image <task_dir>`
# stages an EPHEMERAL build context = environment/ + a fresh _task/ (infra/coresident/
# -> _task/coresident/, ../tests/ -> _task/grader/) just before the build, so the COPYs
# below resolve. There is NO committed _task/. _task/ is build context ONLY — the
# explicit per-file COPYs above are the sole things that populate /app, so the
# grader (including tests/holdout.py and tests/data/hidden/) never enters /app.

# 1. The co-resident mechanism + its installer.
COPY _task/coresident/ /opt/task_infra/
RUN  /opt/task_infra/install.sh

# 2. The grader dir: root-owned, 0700, holds this task's tests/ (= _task/grader/).
COPY _task/grader/ /opt/task_grader/
RUN  chown -R root:root /opt/task_grader && chmod 700 /opt/task_grader

# 3. Daemon + oracle config. The daemon runs TASK_ORACLE_CMD as root against /app.
#    HANDOUT_DIR is the staged pristine mirror of the fixed files that
#    step_1_submission.restore_fixed_files restores from AND that
#    step_2_runner.stage_worker copies the scored worker tree out of.
ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/usr/local/bin/python3 -I -B /opt/task_grader/loop_test_cli.py" \
    HANDOUT_DIR=/opt/task_grader/_handout
# Submit-time source snapshots (loop_test_server.py): the editable configuration
# plus the whole callback directory. `tar.add` recurses through candidate, so
# helper subpackages are captured too. The authoritative simulator and hidden
# data remain grader-owned and are never copied into /app.
ENV TASK_SNAPSHOT_PATHS="candidate config.yaml"
# Budgets arrive as build args: `climb build-image` injects them from
# task.toml ([budgets].max_tests, [budgets].oracle_timeout_sec, [agent].timeout_sec).
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=1800
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

# The loop-test daemon is started by the native [environment.healthcheck] command
# (task_healthcheck.sh), which harbor runs as root before agent setup.

CMD ["bash"]
