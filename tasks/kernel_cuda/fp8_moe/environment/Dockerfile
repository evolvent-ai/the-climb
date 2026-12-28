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
COPY constraints.txt /tmp/task_constraints.txt
# The pinned stack installs once into root-owned /opt/fib-venv - read-only
# behind the agent wall and the only interpreter any scoring process runs.
# /app/.venv is the agent's writable dev-loop venv; it sees the same packages
# through a .pth, and nothing installed or edited under /app reaches scoring.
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

# The scoring denominator and every candidate that wraps flashinfer's trtllm
# MoE load one JIT module whose cold nvcc build cost each leg 10-22 min on
# B200 hosts and overran the stress leg's 600 s per-call cap. It is built once
# here into the venv's AOT directory, which flashinfer consults before it
# compiles and which the jail already binds read-only (prewarm_flashinfer.py).
# The JIT workspace holds only build intermediates and is dropped with the layer.
COPY prewarm_flashinfer.py /tmp/task_prewarm_flashinfer.py
RUN FLASHINFER_CUDA_ARCH_LIST=10.0a FLASHINFER_WORKSPACE_BASE=/tmp/task_fi_prewarm \
        /opt/fib-venv/bin/python /tmp/task_prewarm_flashinfer.py \
    && rm -rf /tmp/task_fi_prewarm /tmp/task_prewarm_flashinfer.py

COPY config.toml /app/config.toml
COPY definition.json /app/definition.json
COPY solution/ /app/solution/
COPY scripts/ /app/scripts/

COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
COPY _task/grader/ /opt/task_grader/

RUN GIT_LFS_SKIP_SMUDGE=1 git clone \
      https://huggingface.co/datasets/flashinfer-ai/mlsys26-contest \
      /opt/task_grader/dataset \
    && cd /opt/task_grader/dataset \
    && GIT_LFS_SKIP_SMUDGE=1 git checkout 5e832ce88dd1013032b22a0e942979d7d2769cc3 \
    && git lfs pull --include='blob/workloads/moe/moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048/**' \
    && /opt/fib-venv/bin/python /opt/task_grader/prepare_dataset.py \
       --source /opt/task_grader/dataset --visible /app/devset \
    && rm -rf /opt/task_grader/dataset/.git \
    && chown -R root:root /opt/task_grader \
    && chmod -R go-rwx /opt/task_grader \
    && chmod -R a+rX /app/devset /app/scripts /app/solution /app/config.toml /app/definition.json \
    && mkdir -p /logs/verifier

ARG TASK_MAX_TESTS=10
# Default matches [budgets].oracle_timeout_sec (climb build-image
# overrides it from task.toml; a raw docker build must not bake a smaller
# wall that kills a test() call between its 2200 s candidate and 1900 s stress legs).
ARG TASK_ORACLE_TIMEOUT_SEC=4200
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
