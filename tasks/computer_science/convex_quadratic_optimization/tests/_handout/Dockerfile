FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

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
        bubblewrap build-essential ca-certificates git \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir uv==0.9.20 pyyaml==6.0.2

WORKDIR /app
COPY pyproject.toml uv.lock /app/
# The writable venv inherits the image-pinned CUDA-enabled torch/numpy stack.
RUN python -m venv --system-site-packages /app/.venv \
    && chmod -R o+rX /app/.venv

COPY solver.py config.yaml /app/
COPY interface.py evaluate.py problem.py numpy_policy.py problem_description.txt generate_visible_cases.py /app/
RUN python /app/generate_visible_cases.py --output-dir /app/data
RUN python -c "import ast, torch; tree=ast.parse(open('/app/solver.py').read()); assert torch.__version__.startswith('2.7.1'); assert any(isinstance(n, ast.FunctionDef) and n.name == 'solve' for n in tree.body)"

ENV PYTHONPATH=/app

COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
RUN install -d -o root -g root -m 0700 /var/lib/task/private
COPY _task/grader/ /opt/task_grader/
RUN test -f /opt/task_grader/private/release_panel_v3.json || \
        (echo "missing maintainer-owned fixed release panel" >&2; exit 1) && \
    chown -R root:root /opt/task_grader && \
    chmod 700 /opt/task_grader /opt/task_grader/private && \
    chmod 600 /opt/task_grader/private/release_panel_v3.json && \
    /opt/conda/bin/python3 -I /opt/task_grader/final_panel.py && \
    /opt/conda/bin/python3 -I /opt/task_grader/fixed_suite.py && \
    setpriv --reuid 65534 --regid 65534 --clear-groups \
        /opt/conda/bin/python3 -c "import numpy, torch"

ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/opt/conda/bin/python3 -I /opt/task_grader/loop_test_cli.py" \
    TASK_PREBUILT_VENV=/opt/conda \
    TASK_REFERENCE_PYTHON=/opt/conda/bin/python3 \
    HANDOUT_DIR=/opt/task_grader/_handout \
    TASK_SNAPSHOT_PATHS="*.py config.yaml" \
    TASK_EVALUATION_EVIDENCE_DIR=/var/lib/task/evaluations \
    TASK_PRIVATE_AUDIT_RECEIPT=/opt/task_grader/private/last_evaluation.json

ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=5340
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

CMD ["bash"]
