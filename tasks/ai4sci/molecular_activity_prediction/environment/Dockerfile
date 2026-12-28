# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS task_data
RUN python -m pip install --no-cache-dir huggingface_hub==0.36.0
COPY download_data.py hf-data.json /build/
RUN --mount=type=secret,id=hf_token,required=true \
    --mount=type=tmpfs,target=/tmp/hf \
    python /build/download_data.py --output /out \
        --token-file /run/secrets/hf_token --cache-dir /tmp/hf

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl git libgomp1 libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*
RUN /usr/local/bin/python3 -m pip install --no-cache-dir uv==0.11.27 PyYAML==6.0.2

WORKDIR /app
COPY pyproject.toml uv.lock /app/
# CUDA runtime libraries are supplied by the locked PyTorch cu126 wheels.
# Image building does not require a GPU.
RUN UV_PROJECT_ENVIRONMENT=/opt/ionizable-tp-venv uv sync --frozen --no-dev --extra gpu --python /usr/local/bin/python3 \
    && chmod -R o+rX /opt/ionizable-tp-venv
ENV TASK_PREBUILT_VENV=/opt/ionizable-tp-venv
ENV VIRTUAL_ENV=/opt/ionizable-tp-venv
ENV PATH="/opt/ionizable-tp-venv/bin:${PATH}"

COPY interface.py solution.py score_local.py /app/
COPY config.yaml assets.json /app/
COPY data/manifest.json /app/data/manifest.json
COPY --from=task_data /out/environment/data/train.csv /app/data/train.csv
COPY data/manifest.json /data/ionizable_tp/manifest.json
COPY --from=task_data /out/environment/data/train.csv /data/ionizable_tp/train.csv
RUN chmod -R a+rX /data/ionizable_tp

# --- The Climb shared runtime; staged by climb build-image ---
COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
COPY _task/grader/ /opt/task_grader/
COPY --from=task_data /out/tests/ /opt/task_grader/
RUN chown -R root:root /opt/task_grader && chmod 700 /opt/task_grader
ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/usr/local/bin/python3 -I /opt/task_grader/loop_test_cli.py"
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=2700
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

CMD ["bash"]
