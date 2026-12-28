# Base pinned by digest: the tag is documentation, the digest decides.
# A tag re-point must never silently change rebuild output (pinned
# 2026-08-31 from the tag's then-current manifest-list digest).
FROM flashinfer/flashinfer-ci-cu132:20260401-2c675fb@sha256:23773c78e2dfce6297642b3bf8ed4d5565f3d13d8bd351c51943e96efc312109

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_MODULE_LOADING=EAGER \
    TORCH_CUDA_ARCH_LIST=10.0a \
    VIRTUAL_ENV=/app/.venv \
    PATH=/app/.venv/bin:${PATH} \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git git-lfs ninja-build python3.12-venv \
    && rm -rf /var/lib/apt/lists/* \
    && git lfs install --system

WORKDIR /app
# The L2 reference (Dao-AILab/gram-newton-schulz v0.1.6) runs its CuTeDSL
# symmetric-GEMM backend, which its pyproject pins to exactly these two. They
# go into the conda base env rather than /opt/fib-venv because both venvs
# below are --system-site-packages and must see one cutlass: quack 0.5.0 does
# not import against the base image's cutlass-dsl 4.4.2, and a venv-only
# install would leave /app/.venv on 4.4.2. Exact pins, so constraints.txt
# (the /opt/fib-venv resolve) is not involved.
RUN /opt/conda/envs/py312/bin/python -m pip install --no-cache-dir \
       'quack-kernels==0.5.0' 'nvidia-cutlass-dsl[cu13]==4.5.2'

# The pinned stack installs once into root-owned /opt/fib-venv - read-only
# behind the agent wall and the only interpreter any scoring process runs.
# /app/.venv is the agent's writable dev-loop venv; it sees the same packages
# through a .pth, and nothing installed or edited under /app reaches scoring.
COPY constraints.txt /tmp/task_constraints.txt
RUN python -m venv --system-site-packages /opt/fib-venv \
    && /opt/fib-venv/bin/pip install --no-cache-dir -c /tmp/task_constraints.txt \
       'pydantic>=2,<3' 'safetensors>=0.5' 'docstring-parser>=0.16' 'pyyaml>=6' \
       'cupti-python==13.2.0' \
    && /opt/fib-venv/bin/pip install --no-cache-dir --no-deps \
       'flashinfer-python==0.6.4' 'flashinfer-cubin==0.6.4' \
       'git+https://github.com/flashinfer-ai/flashinfer-bench.git@40e6ca7844b514eb4b1c7edba6d6a7377df57870' \
    && chmod -R a+rX /opt/fib-venv \
    && python -m venv --system-site-packages /app/.venv \
    && printf '%s\n' "$(/opt/fib-venv/bin/python -c 'import site; print(site.getsitepackages()[0])')" \
       > "$(/app/.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/zz_fib_grader.pth" \
    && rm /tmp/task_constraints.txt

COPY config.toml /app/config.toml
COPY definition.json /app/definition.json
COPY solution/ /app/solution/
COPY scripts/ /app/scripts/

COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
COPY _task/grader/ /opt/task_grader/

RUN /opt/fib-venv/bin/python /opt/task_grader/prepare_dataset.py \
       --source /opt/task_grader/dataset --visible /app/devset \
    && rm -rf /opt/task_grader/dataset/.git \
    && chown -R root:root /opt/task_grader \
    && chmod -R go-rwx /opt/task_grader \
    && chmod -R a+rX /app/devset /app/scripts /app/solution /app/config.toml /app/definition.json \
    && mkdir -p /logs/verifier

ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=3000
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/opt/fib-venv/bin/python -I /opt/task_grader/loop_test_cli.py" \
    TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC} \
    TASK_SNAPSHOT_PATHS="config.toml solution solution.json"

CMD ["bash"]
