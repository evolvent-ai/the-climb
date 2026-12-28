FROM python:3.13-slim-bookworm
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    VIRTUAL_ENV=/app/.venv \
    OPENBLAS_NUM_THREADS=1 \
    OPENBLAS_CORETYPE=Haswell \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PATH="/app/.venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir --break-system-packages uv==0.9.20

WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN uv sync --frozen && chmod -R o+rX /app/.venv
RUN UV_PROJECT_ENVIRONMENT=/opt/frontierstats-venv uv sync --frozen \
    && chown -R root:root /opt/frontierstats-venv \
    && chmod -R o+rX /opt/frontierstats-venv

COPY candidate.py config.yaml /app/
COPY interface.py contract.py evaluate.py simulator.py metrics.py protocol.py search_api.py problem_description.txt instance_schema.json solution_schema.json /app/
RUN python3 -m py_compile /app/interface.py /app/contract.py /app/search_api.py /app/candidate.py
ENV PYTHONPATH=/app

COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
COPY _task/grader/ /opt/task_grader/
RUN install -m 0600 /opt/task_grader/production_generator.py \
        /opt/task_grader/private/hidden_generator_v5.py && \
    sha256sum /opt/task_grader/private/hidden_generator_v5.py | cut -d' ' -f1 \
        > /opt/task_grader/private/hidden_generator_v5.sha256
RUN test -f /opt/task_grader/private/release_panel_private_v5.json || \
        (echo "missing fixed private release panel" >&2; exit 1) && \
    test -f /opt/task_grader/private/hidden_generator_v5.py || \
        (echo "missing private generator" >&2; exit 1) && \
    test "$(sha256sum /opt/task_grader/private/hidden_generator_v5.py | cut -d' ' -f1)" = \
        "$(tr -d '[:space:]' < /opt/task_grader/private/hidden_generator_v5.sha256)" || \
        (echo "private generator revision mismatch" >&2; exit 1) && \
    cmp /opt/task_grader/production_generator.py /opt/task_grader/private/hidden_generator_v5.py && \
    chown -R root:root /opt/task_grader && \
    chmod 700 /opt/task_grader /opt/task_grader/private && \
    chmod 600 /opt/task_grader/private/release_panel_private_v5.json \
        /opt/task_grader/private/hidden_generator_v5.py \
        /opt/task_grader/private/hidden_generator_v5.sha256 && \
    /opt/frontierstats-venv/bin/python -I /opt/task_grader/final_panel.py

ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_GRADER_PYTHON=/opt/frontierstats-venv/bin/python \
    TASK_REFERENCE_VENV=/opt/frontierstats-venv \
    TASK_PRIVATE_GENERATOR_PATH=/opt/task_grader/private/hidden_generator_v5.py \
    TASK_PRIVATE_GENERATOR_SHA256_FILE=/opt/task_grader/private/hidden_generator_v5.sha256 \
    TASK_PRIVATE_PANEL_PATH=/opt/task_grader/private/release_panel_private_v5.json \
    TASK_PRIVATE_AUDIT_RECEIPT=/opt/task_grader/private/evaluation_audit.json \
    TASK_EVALUATION_EVIDENCE_DIR=/var/lib/task/evaluations \
    TASK_ORACLE_CMD="/opt/frontierstats-venv/bin/python -I /opt/task_grader/loop_test_cli.py" \
    HANDOUT_DIR=/opt/task_grader/_handout \
    TASK_SNAPSHOT_PATHS="*.py config.yaml"
RUN /opt/frontierstats-venv/bin/python -I -c \
    "import json,sys; sys.path.insert(0, '/opt/task_grader'); import hidden_generator,verify; bounds=json.load(open('/opt/task_grader/calibration/reference_bounds.json', encoding='utf-8')); verify._validate_reference_bounds(hidden_generator, bounds)"
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=5340
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

CMD ["bash"]
