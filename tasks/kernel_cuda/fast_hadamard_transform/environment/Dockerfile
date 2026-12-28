# Base pinned by digest: the tag is documentation, the digest decides.
# A tag re-point must never silently change rebuild output (pinned
# 2026-08-31 from the tag's then-current manifest-list digest).
FROM flashinfer/flashinfer-ci-cu132:20260401-2c675fb@sha256:23773c78e2dfce6297642b3bf8ed4d5565f3d13d8bd351c51943e96efc312109 AS base

FROM base AS fht-anchor-builder

RUN apt-get update && apt-get install -y --no-install-recommends git ninja-build \
    && rm -rf /var/lib/apt/lists/*

COPY _task/grader/anchors/dao-sm100-only.patch /tmp/task_anchor_patches/dao-sm100-only.patch
COPY _task/grader/anchors/hadacore-b200.patch /tmp/task_anchor_patches/hadacore-b200.patch

RUN git clone --filter=blob:none https://github.com/Dao-AILab/fast-hadamard-transform.git /tmp/dao-src \
    && git -C /tmp/dao-src checkout e7706faf8d1c3b9f241e36860640ad1dac644ede \
    && git -C /tmp/dao-src apply /tmp/task_anchor_patches/dao-sm100-only.patch \
    && git clone --filter=blob:none https://github.com/meta-pytorch/applied-ai.git /tmp/hadacore-src \
    && git -C /tmp/hadacore-src checkout 2391954b19988bd76cf3c2ea84c1ce74b68d568b \
    && git -C /tmp/hadacore-src apply /tmp/task_anchor_patches/hadacore-b200.patch

# One wheel directory per upstream: the grader binds each vendor package into
# the leg that needs it by directory name, so which wheel belongs to which
# anchor must be a build fact rather than a filename guess.
RUN mkdir -p /tmp/task_anchor_wheels/dao /tmp/task_anchor_wheels/hadacore /tmp/task_anchor_licenses \
    && cd /tmp/dao-src \
    && FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE MAX_JOBS=8 NVCC_THREADS=8 \
       python -m pip wheel --no-build-isolation --no-deps -w /tmp/task_anchor_wheels/dao . \
    && cd /tmp/hadacore-src/kernels/cuda/inference/hadamard_transform \
    && MAX_JOBS=8 python -m pip wheel --no-build-isolation --no-deps \
       -w /tmp/task_anchor_wheels/hadacore . \
    && cp /tmp/dao-src/LICENSE /tmp/task_anchor_licenses/dao-fast-hadamard-transform.LICENSE \
    && cp /tmp/hadacore-src/LICENSE /tmp/task_anchor_licenses/meta-pytorch-applied-ai.LICENSE

# Base pinned by digest: the tag is documentation, the digest decides.
# A tag re-point must never silently change rebuild output (pinned
# 2026-08-31 from the tag's then-current manifest-list digest).
FROM base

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
RUN /opt/task_infra/install.sh \
    && chown -R root:root /opt/task_infra \
    && chmod -R go-rwx /opt/task_infra
COPY _task/grader/ /opt/task_grader/
COPY --from=fht-anchor-builder /tmp/task_anchor_wheels/ /tmp/task_anchor_wheels/
COPY --from=fht-anchor-builder /tmp/task_anchor_licenses/ /opt/task_grader/vendor_licenses/

RUN mkdir -p /opt/task_grader/vendor \
    && /opt/fib-venv/bin/pip install --no-deps --no-compile \
       --target /opt/task_grader/vendor/dao /tmp/task_anchor_wheels/dao/*.whl \
    && /opt/fib-venv/bin/pip install --no-deps --no-compile \
       --target /opt/task_grader/vendor/hadacore /tmp/task_anchor_wheels/hadacore/*.whl \
    && rm -rf /tmp/task_anchor_wheels

# The grader tree is root-only and the agent wall masks it whole. The scoring
# jail runs as an unprivileged uid and imports the vendor packages through a
# read-only bind, so the tree stays traversable and vendor/ readable.
RUN /opt/fib-venv/bin/python /opt/task_grader/prepare_dataset.py \
       --source /opt/task_grader/dataset --visible /app/devset \
    && rm -rf /opt/task_grader/dataset/.git \
    && chown -R root:root /opt/task_grader \
    && chmod -R go-rwx /opt/task_grader \
    && chmod 711 /opt/task_grader \
    && chmod -R a+rX /opt/task_grader/vendor \
    && chmod -R a+rX /app/devset /app/scripts /app/solution /app/config.toml /app/definition.json \
    && mkdir -p /logs/verifier

ARG TASK_MAX_TESTS=10
# Must equal [budgets].oracle_timeout_sec in task.toml: the daemon's per-call
# kill for one test() call, 100 s above the 2300 s candidate wall in
# tests/pipeline/step_2_runner.py so the wall fires first.
ARG TASK_ORACLE_TIMEOUT_SEC=2400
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
