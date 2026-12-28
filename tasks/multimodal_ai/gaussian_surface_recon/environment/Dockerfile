# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS task_data
RUN python -m pip install --no-cache-dir huggingface_hub==0.36.0
COPY download_data.py hf-data.json /build/
RUN --mount=type=secret,id=hf_token,required=true \
    --mount=type=tmpfs,target=/tmp/hf \
    python /build/download_data.py --output /out \
        --token-file /run/secrets/hf_token --cache-dir /tmp/hf

# CUDA development tools let candidates install their own reconstruction extensions.
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl gnupg \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3.11-venv \
        build-essential git ninja-build \
        libglib2.0-0 libsm6 libxrender1 libxext6 libgl1 libgomp1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11 \
    && python3.11 -m pip install --no-cache-dir uv==0.11.6
RUN python3.11 -m pip install --no-cache-dir --break-system-packages pyyaml
ENV UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_CACHE_DIR=/opt/uv-cache \
    VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:${PATH}"

WORKDIR /app
COPY pyproject.toml /app/pyproject.toml
COPY uv.lock        /app/uv.lock
RUN uv sync --frozen \
    && test -d /app/.venv \
    && chmod -R o+rX /app/.venv \
    && rm -rf /opt/uv-cache

# Independent files: candidate package installs must not alter the evaluator.
# /opt is read-only in the solve jail; the scene worker receives only /app/.venv.
RUN cp -a --reflink=auto /app/.venv /opt/task_eval_venv \
 && /opt/task_eval_venv/bin/python -I -c "import sys; assert sys.prefix == '/opt/task_eval_venv'"

# Pin the evaluator's LPIPS backbone in the image for offline scoring.
ENV TORCH_HOME=/opt/torch_home
RUN /opt/task_eval_venv/bin/python -I -c "import lpips; lpips.LPIPS(net='vgg')" \
 && chmod -R o+rX /opt/torch_home

# Compile the starter's CUDA extensions against the locked Torch environment.
COPY submodules    /app/submodules
RUN set -eu; \
    DGR=/app/submodules/diff-gaussian-rasterization; \
    DGR_URL=https://github.com/graphdeco-inria/diff-gaussian-rasterization.git; \
    DGR_SHA=9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0; \
    GLM_URL=https://github.com/g-truc/glm.git; \
    GLM_SHA=5c46b9c07008ae65cb81ab79cd677ecc1934b903; \
    ok=0; for i in 1 2 3 4; do \
        rm -rf "$DGR" && mkdir -p "$DGR" \
        && git -C "$DGR" init -q \
        && git -C "$DGR" fetch -q --depth 1 "$DGR_URL" "$DGR_SHA" \
        && git -C "$DGR" checkout -q FETCH_HEAD \
        && mkdir -p "$DGR/third_party/glm" \
        && git -C "$DGR/third_party/glm" init -q \
        && git -C "$DGR/third_party/glm" fetch -q --depth 1 "$GLM_URL" "$GLM_SHA" \
        && git -C "$DGR/third_party/glm" checkout -q FETCH_HEAD \
        && ok=1 && break; \
        echo "rasterizer fetch attempt $i/4 failed; retrying" >&2; sleep 10; \
    done; [ "$ok" = "1" ]; \
    find "$DGR" -name .git -prune -exec rm -rf {} + \
 && TORCH_CUDA_ARCH_LIST="9.0" uv pip install --no-build-isolation \
        ./submodules/diff-gaussian-rasterization ./submodules/simple-knn ./submodules/fused-ssim \
 && python -c "import diff_gaussian_rasterization, simple_knn, fused_ssim" \
 && rm -rf /app/submodules/*/build \
 && chmod -R o+rX /app/.venv /app/submodules

# The method and config are editable; interface.py is the fixed contract.
COPY interface.py /app/interface.py
COPY config.yaml  /app/config.yaml
COPY method       /app/method
COPY eval         /app/eval
RUN chmod -R o+rX /app/interface.py /app/config.yaml /app/method /app/eval

# Install the verified visible pool at its original workspace path.
COPY --from=task_data /out/data/ /app/data/
RUN chmod -R o+rX /app/data
ENV HF_HUB_OFFLINE=1

# --- The Climb Bench co-resident loop-test layer (infra/coresident) --------------------

COPY _task/coresident/ /opt/task_infra/
RUN  /opt/task_infra/install.sh

COPY --chown=0:0 _task/grader/ /opt/task_grader/
RUN chmod 700 /opt/task_grader \
 && cmp /app/interface.py /opt/task_grader/_handout/interface.py \
 && install -m 0644 /opt/task_grader/_handout/interface.py /opt/interface.py

COPY --from=task_data /out/hidden/ /opt/task_grader/assets/hidden/

ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/opt/task_eval_venv/bin/python3 -I /opt/task_grader/loop_test_cli.py" \
    HANDOUT_DIR=/opt/task_grader/_handout \
    ORIG_DIR=/opt/task_grader/assets/hidden \
    INTERFACE_PY=/opt/interface.py
ARG TASK_MAX_TESTS=10
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS}
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}
ARG TASK_ORACLE_TIMEOUT_SEC=18000
ENV TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC}
ENV TASK_SNAPSHOT_PATHS="*.py *.yaml *.yml *.json *.toml *.cfg *.txt method"
# Persistent pretrained resources are writable during development and read-only to scored workers.
RUN mkdir -p /models && chmod 1777 /models
ENV TASK_BIND_RW="/root /tmp/codex-home /tmp/codex-secrets /models"

ENV UV_CACHE_DIR=/tmp/uv-cache
CMD ["bash"]
