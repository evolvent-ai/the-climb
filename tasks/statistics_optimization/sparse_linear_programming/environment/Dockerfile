# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS task_data
RUN python -m pip install --no-cache-dir huggingface_hub==0.36.0
COPY download_data.py hf-data.json private-inputs.json /build/
RUN --mount=type=secret,id=hf_token,required=true \
    --mount=type=tmpfs,target=/tmp/hf \
    python /build/download_data.py --output /out \
        --token-file /run/secrets/hf_token --cache-dir /tmp/hf \
    && python /build/download_data.py --manifest /build/private-inputs.json --output /private \
        --token-file /run/secrets/hf_token --cache-dir /tmp/hf

FROM python:3.12-slim-bookworm AS task_sources
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY build/ /build/
COPY upstream/ /upstream/
RUN python /build/materialize_upstream.py --source-root /upstream --output /sources/vendor

FROM ghcr.io/evolvent-ai/task-sparse-linear-programming-runtime-base@sha256:c047319938c6fb389295a5d0b28ea76138e2b0d0e54b2fa34a765e17539effea

COPY _task/grader/ /opt/task_grader/
COPY _task/coresident/ /opt/task_infra/
COPY --from=task_data /private/ /opt/task_grader/private/
COPY --from=task_data /out/environment/data/public/ /tmp/task-overlay/public/
COPY data/public/ /tmp/task-overlay/public/
COPY tools/ /tmp/task-overlay/tools/
COPY source/ /tmp/task-overlay/source/
COPY --from=task_sources /sources/vendor/ /tmp/task-overlay/vendor/
COPY examples/ /tmp/task-overlay/examples/
COPY task_candidate_adapter.c build_candidate.py evaluate.py interface.py config.yaml healthcheck.sh main_jail.sh /tmp/task-overlay/
COPY install_parent_overlay.py /tmp/install_parent_overlay.py
RUN --network=none /usr/bin/python3 -I /tmp/install_parent_overlay.py \
    && cd /app \
    && /usr/local/bin/task_build_candidate \
    && rm -rf /app/.candidate-build /tmp/task-overlay /tmp/install_parent_overlay.py \
    && chown -R root:root /opt/task_grader /opt/task-data /opt/task-tools /opt/task-build-inputs /opt/task-runtime \
    && chmod -R a-w /opt/task_grader /opt/task-data /opt/task-tools /opt/task-build-inputs /opt/task-runtime

ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=7200
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV PYTHONPATH=/opt/task-tools:/opt/task_grader \
    JULIA_DEPOT_PATH=/tmp/task-julia-depot \
    TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_ORACLE_CMD="/usr/bin/python3 -I /opt/task_grader/loop_test_cli.py" \
    TASK_APP_DIR=/app TASK_TESTS_DIR=/opt/task_grader TASK_INFRA_DIR=/opt/task_infra \
    HANDOUT_DIR=/opt/task_grader/_handout TESTS_DIR=/opt/task_grader APP_DIR=/app \
    TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}
WORKDIR /app
CMD ["sleep", "infinity"]
