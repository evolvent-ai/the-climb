# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS task_data
RUN python -m pip install --no-cache-dir huggingface_hub==0.36.0
COPY download_data.py hf-data.json /build/
RUN --mount=type=secret,id=hf_token,required=true \
    --mount=type=tmpfs,target=/tmp/hf \
    python /build/download_data.py --output /out \
        --token-file /run/secrets/hf_token --cache-dir /tmp/hf

FROM nvidia/cuda:12.8.0-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV TOKENIZERS_PARALLELISM=false
ENV WANDB_MODE=disabled
ENV OMP_NUM_THREADS=4
ENV TORCHINDUCTOR_COMPILE_THREADS=4

# The scoring venv lives at /opt (never under /app) so it can never enter the
# source-only rebuild copy. torch 2.9.1 / transformers 5.10.2 = the environment
# the reference rungs were signed under.
ENV VIRTUAL_ENV=/opt/specdec-venv
ENV PATH="/opt/specdec-venv/bin:${PATH}"
ENV TASK_PREBUILT_VENV=/opt/specdec-venv

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common gnupg ca-certificates build-essential curl git \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev python3-pip \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
COPY pyproject.toml /app/pyproject.toml
RUN python3.11 -m venv /opt/specdec-venv \
 && /opt/specdec-venv/bin/pip install --no-cache-dir --upgrade pip \
 && /opt/specdec-venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 \
 && /opt/specdec-venv/bin/pip install --no-cache-dir -r /app/requirements.txt \
 && test ! -e /app/.venv \
 && chmod -R o+rX /opt/specdec-venv
# The shared-mode verifier reads l*/meta.yaml under system python3 too.
RUN python3 -m pip install --break-system-packages --no-cache-dir pyyaml

# The agent workspace: the FROZEN harness (deepspec/, hash-checked against
# tests/_handout/ at score time), the editable starter package (draft_algo/),
# the dev prompt split, upstream licenses and the convenience entry.
COPY deepspec/     /app/deepspec/
COPY draft_algo/   /app/draft_algo/
COPY eval_prompts/ /app/eval_prompts/
COPY --from=task_data /out/environment/eval_prompts/ /app/eval_prompts/
COPY interface.py  /app/interface.py
COPY licenses/     /app/licenses/
RUN chmod -R a-w /app/licenses /app/eval_prompts /app/deepspec \
 && chmod -R a+rX /app/licenses /app/eval_prompts /app/deepspec

# Materialize the original corpus and pinned public target files from HF.
# Agent and candidate jails bind /data and /models read-only. Hidden prompts
# remain exclusively under /opt/task_grader/eval_prompts_hidden.
COPY --from=task_data /out/data/ /data/
COPY --from=task_data /out/models/ /models/
# Preserve the historical chat template; the other target files match upstream.
COPY target_tokenizer_config.json /models/qwen3-0.6b/tokenizer_config.json
RUN printf '%s\n' 'bbc2c089e3bef8753f63348c10595767be8998bc6ca7c7ebcaada346d401fba8  /models/qwen3-0.6b/tokenizer_config.json' | sha256sum --check --strict -
RUN mkdir -p /hidden /logs/verifier /app/runs

# Build-time sanity check (not a scoring boundary): the harness and every
# starter package import, and the starter has the four mandatory files.
RUN python3 - <<'PY'
import importlib, sys
sys.path.insert(0, "/app")
for m in ("deepspec.recipe", "deepspec.eval.harness_sampler", "deepspec.trainer", "draft_algo.modeling",
          "draft_algo.loss", "draft_algo.draft_ops", "draft_algo.config"):
    importlib.import_module(m)
print("[build] harness + packages import OK", flush=True)
PY

ENV PYTHONPATH=/app

# --- The Climb co-resident loop-test layer (infra/coresident) -------------
# `climb build-image <task_dir>` stages environment/ + a fresh _task/
# (repo infra/coresident/ -> _task/coresident/, this task's tests/ -> _task/grader/)
# into an ephemeral build context; _task/ is never committed and never COPY'd
# into /app, so the grader (and the hidden prompts under it) is absent there.
RUN apt-get update \
 && apt-get install -y --no-install-recommends bubblewrap \
 && rm -rf /var/lib/apt/lists/*
COPY _task/coresident/ /opt/task_infra/
RUN  /opt/task_infra/install.sh
COPY _task/grader/ /opt/task_grader/
COPY _task/grader/_baseline/data_identity.json /data/identity.json
COPY --from=task_data /out/tests/ /opt/task_grader/
RUN  chown -R root:root /opt/task_grader && chmod 700 /opt/task_grader
RUN mkdir -p /run/task && chmod 755 /run/task \
 && touch /var/log/loop-test.log && chmod 644 /var/log/loop-test.log
# The daemon runs TASK_ORACLE_CMD as root against /app (`python3` resolves to the
# prebuilt venv via PATH; the hidden-split eval needs its torch + the GPUs).
# TASK_BIND_RO makes the read-only data/target mounts visible inside the agent
# shell jail. max_tests mirrors task.toml [budgets].max_tests.
ENV TASK_SERVER=/opt/task_infra/reporting/public_rejections_v1.py \
    TASK_PUBLIC_REJECTION_TASK=speculative_decoding \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="python3 -I /opt/task_grader/loop_test_cli.py" \
    TASK_BIND_RO="/data /models"
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=3000
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

CMD ["bash"]
