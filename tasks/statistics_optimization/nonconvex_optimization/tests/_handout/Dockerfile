FROM python:3.12-slim-bookworm@sha256:d50fb7611f86d04a3b0471b46d7557818d88983fc3136726336b2a4c657aa30b AS builder
ENV NPY_DISABLE_CPU_FEATURES=AVX,AVX2,AVX512CD,AVX512F,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_KNL,AVX512_KNM,AVX512_SKX,AVX512_SPR,F16C,FMA3,POPCNT,SSE41,SSE42,SSSE3 \
    OPENBLAS_CORETYPE=Haswell \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1
WORKDIR /build
COPY landscapes.py numpy_policy.py generate_visible_instances.py /build/
RUN python3 -m pip install --no-cache-dir numpy==2.2.6 && \
    mkdir -p /out && \
    python3 /build/generate_visible_instances.py --output-dir /out/data \
        > /out/visible_numpy_generation_runtime.json

FROM python:3.12-slim-bookworm@sha256:d50fb7611f86d04a3b0471b46d7557818d88983fc3136726336b2a4c657aa30b
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    NPY_DISABLE_CPU_FEATURES=AVX,AVX2,AVX512CD,AVX512F,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_KNL,AVX512_KNM,AVX512_SKX,AVX512_SPR,F16C,FMA3,POPCNT,SSE41,SSE42,SSSE3 \
    OPENBLAS_NUM_THREADS=1 \
    OPENBLAS_CORETYPE=Haswell \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        bubblewrap build-essential ca-certificates git procps python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir --break-system-packages uv==0.9.20 \
    && python3 -m pip install --no-cache-dir --break-system-packages \
        numpy==2.2.6 pyyaml==6.0.2 scipy==1.16.2 \
    && python3 -m venv --system-site-packages /opt/task-reference-venv \
    && chmod -R o+rX /opt/task-reference-venv

WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN uv sync --frozen && chmod -R o+rX /app/.venv

COPY optimizer.py config.yaml /app/
COPY interface.py evaluate.py landscapes.py numpy_policy.py problem_description.txt /app/
COPY --from=builder /out/data /app/data
RUN python3 -c "import ast; tree=ast.parse(open('/app/optimizer.py').read()); assert any(isinstance(n, ast.FunctionDef) and n.name == 'optimize' for n in tree.body)"

ENV PYTHONPATH=/app

# The Climb Bench co-resident loop-test layer. `climb build-image` stages
# these two directories into the ephemeral build context.
COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
RUN install -d -o root -g root -m 0700 /var/lib/task/private
COPY _task/grader/ /opt/task_grader/
COPY --from=builder /out/visible_numpy_generation_runtime.json /opt/task_grader/private/visible_numpy_generation_runtime.json
RUN test -f /opt/task_grader/private/release_panel_v7.json || \
        (echo "missing maintainer-owned fixed release panel" >&2; exit 1) && \
    chown -R root:root /opt/task_grader && \
    chmod 700 /opt/task_grader /opt/task_grader/private && \
    chmod 600 /opt/task_grader/private/release_panel_v7.json && \
    chmod 600 /opt/task_grader/private/visible_numpy_generation_runtime.json && \
    /usr/local/bin/python3 -I /opt/task_grader/final_panel.py && \
    /usr/local/bin/python3 -I /opt/task_grader/fixed_suite.py && \
    setpriv --reuid 65534 --regid 65534 --clear-groups \
        /usr/local/bin/python3 -c "import numpy, scipy"

ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_EVALUATION_EVIDENCE_DIR=/var/lib/task/evaluations \
    TASK_PRIVATE_AUDIT_RECEIPT=/opt/task_grader/private/last_evaluation.json \
    TASK_ORACLE_CMD="/usr/local/bin/python3 -I /opt/task_grader/loop_test_cli.py" \
    TASK_REFERENCE_PYTHON=/opt/task-reference-venv/bin/python3 \
    HANDOUT_DIR=/opt/task_grader/_handout \
    TASK_SNAPSHOT_PATHS="*.py config.yaml tnc_config.yaml l3 tnc_native"

ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=5340
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

CMD ["bash"]
