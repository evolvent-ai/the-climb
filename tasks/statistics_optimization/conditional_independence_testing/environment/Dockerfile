FROM python:3.13-slim
ENV DEBIAN_FRONTEND=noninteractive \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell \
    NPY_DISABLE_CPU_FEATURES=AVX512F,AVX2,FMA3 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    VIRTUAL_ENV=/app/.venv \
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
COPY interface.py conditional_generator.py contract.py evaluate.py simulator.py metrics.py problem_description.txt /app/
RUN python3 -m py_compile /app/interface.py /app/conditional_generator.py /app/contract.py /app/candidate.py
ENV PYTHONPATH=/app

COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
# Preserve the calibrated runtime bytes while other tasks retain their executor.
COPY _task/coresident/candidate_exec_v2.py /opt/task_infra/candidate_exec.py
COPY _task/grader/ /opt/task_grader/
RUN test -f /opt/task_grader/private/release_panel_v10.json || \
        (echo "missing maintainer-owned fixed release panel" >&2; exit 1) && \
    chown -R root:root /opt/task_grader && \
    chmod 700 /opt/task_grader /opt/task_grader/private && \
    chmod 600 /opt/task_grader/private/release_panel_v10.json && \
    /opt/frontierstats-venv/bin/python -I /opt/task_grader/final_panel.py

ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_GRADER_PYTHON=/opt/frontierstats-venv/bin/python \
    TASK_REFERENCE_VENV=/opt/frontierstats-venv \
    TASK_PRIVATE_PANEL_PATH=/opt/task_grader/private/release_panel_v10.json \
    TASK_ORACLE_CMD="/opt/frontierstats-venv/bin/python -I /opt/task_grader/loop_test_cli.py" \
    HANDOUT_DIR=/opt/task_grader/_handout \
    TASK_SNAPSHOT_PATHS="*.py config.yaml"
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=5520
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

CMD ["bash"]
