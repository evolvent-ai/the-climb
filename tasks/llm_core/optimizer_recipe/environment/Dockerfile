# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS task_data
RUN python -m pip install --no-cache-dir huggingface_hub==0.36.0
COPY download_data.py hf-data.json /build/
# The exact training cache exceeds RAM; the downloader removes its disk-backed
# TemporaryDirectory before this layer is committed. The token stays a secret mount.
RUN --mount=type=secret,id=hf_token,required=true \
    python /build/download_data.py --output /out \
        --token-file /run/secrets/hf_token --cache-dir /tmp

FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV TOKENIZERS_PARALLELISM=false
ENV WANDB_MODE=disabled

# uv-managed venv lives at /opt (off /app/.venv) so it never enters the
# source-only scoring copy. torch 2.8.0/cu128 = the residual_connection stack
# (all final rung pairs were re-signed on Torch 2.8.0/cu128 after migration;
# per-rung metadata preserves the original score and source hashes).
ENV UV_PROJECT_ENVIRONMENT=/opt/optrec-venv
ENV VIRTUAL_ENV=/opt/optrec-venv
ENV PATH="/opt/optrec-venv/bin:${PATH}"
ENV UV_CACHE_DIR=/opt/uv-cache

# System packages + Python 3.11 (uv builds the venv against this interpreter).
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common gnupg ca-certificates \
        build-essential curl git \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev python3-pip \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir uv==0.9.20

WORKDIR /app

# Manifest first (layer-cache friendly). --frozen: install the lock verbatim,
# no re-resolve. Build fails if a stray /app/.venv is created (env must live
# at /opt so it never enters the source-only scoring copy).
COPY pyproject.toml /app/pyproject.toml
COPY uv.lock /app/uv.lock
RUN mkdir -p /opt/uv-cache
RUN uv sync --frozen \
    && test ! -e /app/.venv \
    && test -d /opt/uv-cache && rm -rf /opt/uv-cache/*

# Editable method: climb/optimizer.py; declaration: config.yaml.
# Frozen files are listed in task.toml and restored from tests/_handout/.
COPY climb/     /app/climb/
COPY build/ /tmp/task-source-build/
COPY upstream/ /tmp/task-upstream/
RUN python3 /tmp/task-source-build/materialize_upstream.py \
        --source-root /tmp/task-upstream --output /app/vendor \
    && rm -rf /tmp/task-source-build /tmp/task-upstream
COPY interface.py /app/interface.py
COPY config.yaml /app/config.yaml


RUN mkdir -p /logs/verifier

# --- The Climb co-resident loop-test layer (infra/coresident) -------------
# Harbor builds the AGENT image with context_dir=environment/, so this
# Dockerfile can only COPY from inside environment/. The repo-root mechanism
# (infra/coresident/) and this task's grader (../tests/) are staged under
# environment/_task/ by `climb build-image` (ephemeral, gitignored):
# _task/coresident/ = the mechanism, _task/grader/ = this task's tests/.
# _task/ is build context ONLY — the explicit per-file COPYs above are the sole
# things that populate /app, so the grader (and the hidden-eval plumbing under
# it) never enters /app.

# 1. The co-resident mechanism + its installer (apt bubblewrap + setpriv; the
#    four command-line components onto PATH; the daemon's socket + log dirs).
#    The agent's MAIN process is jailed via the Jailed* harness
#    (harbor run --agent-import-path climb_bench.harness:JailedTerminus2);
#    the verifier's rebuild of candidate code goes through
#    /opt/task_infra/candidate_exec.py (tests/pipeline/step_2_runner.py).
COPY _task/coresident/ /opt/task_infra/
RUN  /opt/task_infra/install.sh

# 2. The grader dir: root-owned, 0700, holds this task's tests/ (= _task/grader/).
#    Never bound into the jail; bwrap overlays a tmpfs over it.
COPY _task/grader/ /opt/task_grader/
RUN cp -a /app/vendor /opt/task_grader/_handout/vendor
RUN  chown -R root:root /opt/task_grader && chmod 700 /opt/task_grader \
    && chmod 755 /opt/task_grader/runtime/python3 \
    && install -m 0755 /opt/task_grader/runtime/task_healthcheck.sh /usr/local/bin/task_healthcheck.sh

# 3. Daemon + oracle config. The daemon runs TASK_ORACLE_CMD as root against
#    /app with the fixed venv interpreter in isolated mode. The healthcheck
#    wrapper applies the same interpreter to its root control helpers; candidate
#    PYTHONPATH is set only inside the training jail. TASK_PREBUILT_VENV pins the
#    interpreter for the grader's subprocesses. TASK_BIND_RO
#    makes the /data training/dev mount visible inside the agent shell jail
#    (bwrap_launch.sh binds it read-only; /dev/nvidia* is auto-globbed).
#
#    The three TASK_* budgets arrive as BUILD ARGS: `climb build-image`
#    injects them from task.toml — [budgets].max_tests, [budgets].oracle_timeout_sec
#    and [agent].timeout_sec — which is the single source (cli.py:_cmd_build_image).
#    A Dockerfile that omits the ARG makes that injection a SILENT no-op, and an
#    empty TASK_AGENT_TIMEOUT_SEC degrades resume.py's in-jail loop to a deadline-less
#    single run: the agent then outlives its budget, bwrap's --die-with-parent never
#    fires, and its leftover GPU work starves the verifier in the same container.
#    The ARG defaults only cover manual `docker build`.
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=25200
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/opt/optrec-venv/bin/python -I /opt/task_grader/loop_test_cli.py" \
    TASK_PREBUILT_VENV=/opt/optrec-venv \
    TASK_BIND_RO=/data \
    TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

# The loop-test daemon is started by the native [environment.healthcheck] command
# (task_healthcheck.sh), which harbor runs as root before agent setup.

CMD ["bash"]

# Immutable HF training shards, public development and grader-only hidden data.
# Split COPY groups keep normal Docker builds below GHCR layer limits.
COPY --from=task_data /out/fwedu_train/train_f00[0-3]_*.bin /data/fwedu_train/
COPY --from=task_data /out/fwedu_train/train_f00[4-7]_*.bin /data/fwedu_train/
COPY --from=task_data /out/fwedu_train/train_f00[89]_*.bin /data/fwedu_train/
COPY --from=task_data /out/fwedu_train/train_f01[0-3]_*.bin /data/fwedu_train/
COPY --from=task_data /out/fwedu_train/manifest.json /data/fwedu_train/manifest.json

# Pinned private HF development bytes and grader-only evaluation bytes.
COPY --from=task_data --chmod=0644 /out/fineweb_clean/dev.bin /data/eval_fwedu/dev.bin
COPY --from=task_data --chmod=0644 /out/fineweb_clean/dev_meta.json /data/eval_fwedu/dev_meta.json
COPY --from=task_data /out/fineweb_clean/test.bin /hidden/eval_fwedu/test.bin
COPY --from=task_data /out/fineweb_clean/test_meta.json /hidden/eval_fwedu/test_meta.json
# The public development directory must be traversable by the candidate uid.
RUN chmod 0755 /data/eval_fwedu \
    && printf '%s\n' '9e5873da3e5ceb790555f518aeac6f837acbb51579bc39c75a589cab693f0ffa  /data/eval_fwedu/dev.bin' \
    '4329d7dbeda3aadf5234a980de47af50ab7ec6b01bad6ddb1457d208e62b6d9e  /data/eval_fwedu/dev_meta.json' \
    '0e73586061f3c420f8969dc378d0705546ea487edce04d5b5e54a2dbfabebd7d  /hidden/eval_fwedu/test.bin' \
    'd8c0129c893ebeb717e581b2adaedc480abb25172a3d2790ec0ec78e32529993  /hidden/eval_fwedu/test_meta.json' | sha256sum --check --strict -
RUN chown -R root:root /hidden && chmod 700 /hidden
