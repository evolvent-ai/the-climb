FROM python:3.13.15-slim-trixie@sha256:cc9dffa47c8294ba9bb795a8dfaeb7b76f2b30acade2c52a461a2999d127eb00 AS bubblewrap
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl meson ninja-build libcap-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://codeload.github.com/containers/bubblewrap/tar.gz/refs/tags/v0.12.0 -o /tmp/bwrap.tar.gz \
    && echo '3f66d9e3f85396f6d7d7fbd2859f277e4fd3a9303341bfe2ff325251bda65fd4  /tmp/bwrap.tar.gz' | sha256sum -c - \
    && tar xf /tmp/bwrap.tar.gz -C /tmp \
    && meson setup /tmp/bwrap-build /tmp/bubblewrap-0.12.0 --prefix=/usr/local \
        -Dassume_kernel=4.19.0 -Dtests=false -Dman=disabled -Dselinux=disabled \
        -Dbash_completion=disabled -Dzsh_completion=disabled \
    && meson compile -C /tmp/bwrap-build -j 4 \
    && meson install -C /tmp/bwrap-build

FROM python:3.13.15-slim-trixie@sha256:cc9dffa47c8294ba9bb795a8dfaeb7b76f2b30acade2c52a461a2999d127eb00
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    VIRTUAL_ENV=/app/.venv \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES=AVX512F,AVX2,FMA3 \
    PATH="/app/.venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates git libgomp1 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir --break-system-packages uv==0.9.20 pyyaml==6.0.3

WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN uv sync --frozen && chmod -R o+rX /app/.venv
RUN UV_PROJECT_ENVIRONMENT=/opt/frontierstats-venv uv sync --frozen \
    && chown -R root:root /opt/frontierstats-venv \
    && chmod -R o+rX /opt/frontierstats-venv

COPY candidate.py config.yaml /app/
COPY interface.py contract.py evaluate.py simulator.py metrics.py protocol.py problem_description.txt /app/
RUN python3 -m py_compile /app/interface.py /app/contract.py /app/candidate.py
ENV PYTHONPATH=/app

COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
# Retain the measured per-procedure private IPC mounts.
COPY _task/coresident/candidate_exec_v2.py /opt/task_infra/candidate_exec.py
COPY --from=bubblewrap /usr/local/bin/bwrap /usr/local/bin/bwrap
RUN test "$(/usr/local/bin/bwrap --version)" = 'bubblewrap 0.12.0'
COPY _task/grader/ /opt/task_grader/
RUN test -f /opt/task_grader/private/release_panel_quality_v2.json || \
        (echo "missing maintainer-owned fixed release panel" >&2; exit 1) && \
    chown -R root:root /opt/task_grader && \
    chmod 700 /opt/task_grader /opt/task_grader/private && \
    chmod 600 /opt/task_grader/private/release_panel_quality_v2.json && \
    /opt/frontierstats-venv/bin/python -I /opt/task_grader/final_panel.py

ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_GRADER_PYTHON=/opt/frontierstats-venv/bin/python \
    TASK_REFERENCE_VENV=/opt/frontierstats-venv \
    TASK_PRIVATE_PANEL_PATH=/opt/task_grader/private/release_panel_quality_v2.json \
    TASK_ORACLE_CMD="/opt/frontierstats-venv/bin/python -I /opt/task_grader/loop_test_cli.py" \
    HANDOUT_DIR=/opt/task_grader/_handout
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=7140
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

CMD ["bash"]
