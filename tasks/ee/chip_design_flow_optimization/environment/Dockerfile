# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv@sha256:479b585dbb7c4ed7246533001c455c501f5b299e4c3e185bf86fad3ac9a72b23 AS uv_binary
FROM openroad/orfs@sha256:6fe655d0d5f33e2f344ec4ce1641b613b7bb90ec4cda279d2407386ed78ff6b3 AS assembled

USER root
ENTRYPOINT []
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_INSTALL_DIR=/usr/local/lib/managed-python \
    UV_CACHE_DIR=/opt/uv-cache \
    UV_LINK_MODE=copy \
    QT_QPA_PLATFORM=offscreen \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

# The immutable upstream image already provides curl, git, Python 3.10, pip,
# venv, GNU time and procps (verified by the first build's package check).
# Python's complete installation is under /usr so captured research venvs can
# run in the scored jail. All installation occurs on the remote builder.
COPY --from=uv_binary /uv /usr/local/bin/uv
RUN --mount=type=cache,id=openroad-uv,target=/opt/uv-cache,sharing=locked \
    uv python install 3.12.12 \
    && ln -s /usr/local/lib/managed-python/cpython-3.12.12-linux-x86_64-gnu/bin/python3.12 /usr/local/bin/python3 \
    && uv pip install --python /usr/local/bin/python3 --system --break-system-packages PyYAML==6.0.2

COPY build/fetch_sources.py /opt/flow_build/fetch_sources.py
RUN --mount=type=cache,id=openroad-source-downloads,target=/opt/source-downloads,sharing=locked \
    /usr/local/bin/python3 /opt/flow_build/fetch_sources.py \
        --source-root /opt/flow/sources \
        --download-cache /opt/source-downloads \
        --orfs-working-tree /opt/flow/OpenROAD-flow-scripts \
    && cp -a /OpenROAD-flow-scripts/tools/install /opt/flow/tools \
    && mkdir -p /app \
    && cp -a /opt/flow/OpenROAD-flow-scripts /app/OpenROAD-flow-scripts

# This helper verifies the exact archive filter, removes only the approved FIFO
# source example from the inherited view, and retains sources/notices. The
# scratch stage below prevents the excluded bytes leaking through lower layers.
COPY build/package_redistribution.py /opt/flow_build/package_redistribution.py
RUN /usr/local/bin/python3 /opt/flow_build/package_redistribution.py \
    --source-root /opt/flow/sources \
    --orfs-tree /OpenROAD-flow-scripts \
    --orfs-tree /opt/flow/OpenROAD-flow-scripts \
    --orfs-tree /app/OpenROAD-flow-scripts \
    --output-root /opt/flow/redistribution

WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN --mount=type=cache,id=openroad-uv,target=/opt/uv-cache,sharing=locked \
    uv sync --frozen --no-dev --python /usr/local/bin/python3

# Keep the original historical tune/sweep entrypoints runnable independently of
# the current research environment's optimizer dependencies.
COPY build/legacy-requirements.lock /opt/flow/manifests/legacy-requirements.lock
RUN --mount=type=cache,id=openroad-uv,target=/opt/uv-cache,sharing=locked \
    uv venv --python /usr/bin/python3 /opt/autotuner_legacy \
    && uv pip sync --python /opt/autotuner_legacy/bin/python --require-hashes --torch-backend cpu \
        /opt/flow/manifests/legacy-requirements.lock \
    && uv venv --python /usr/local/bin/python3 /opt/flow/grader_venv \
    && uv pip install --python /opt/flow/grader_venv/bin/python PyYAML==6.0.2
COPY --chmod=0755 build/openroad-autotuner-legacy /usr/local/bin/openroad-autotuner-legacy

# Export the stable tool/source/dependency filesystem view. The upstream layers
# stay in builder cache, not the published image. Later task and calibration
# updates retain this one cleaned large layer instead of republishing it.
FROM scratch AS runtime
COPY --from=assembled / /
USER root
WORKDIR /app
ENTRYPOINT []
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_INSTALL_DIR=/usr/local/lib/managed-python \
    UV_CACHE_DIR=/opt/uv-cache \
    UV_LINK_MODE=copy \
    QT_QPA_PLATFORM=offscreen \
    OMP_NUM_THREADS=8 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENROAD_EXE=/opt/flow/tools/OpenROAD/bin/openroad \
    YOSYS_EXE=/opt/flow/tools/yosys/bin/yosys \
    VIRTUAL_ENV=/app/.venv \
    PATH=/app/.venv/bin:/opt/flow/tools/OpenROAD/bin:/opt/flow/tools/yosys/bin:/usr/local/bin:/usr/bin:/bin

# Install shared isolation dependencies before mutable task/normalizer layers.
# A calibration-only rebuild must not refresh unpinned distribution packages.
COPY _task/coresident/ /opt/task_infra/
# Use the original signed Ubuntu sources directly; the forwarded corporate
# proxy is slow for these large package indexes. Package selection is unchanged.
RUN env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
    -u all_proxy -u ALL_PROXY \
    PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin /opt/task_infra/install.sh

# Keep the starter at the upstream AutoTuner import path.
COPY starter/__init__.py starter/flow_tuner.py \
    /app/OpenROAD-flow-scripts/tools/AutoTuner/src/autotuner/
COPY toolchain_manifest.json /opt/flow/toolchain_manifest.json
COPY build/apply_flow_adapter.py /opt/flow_build/apply_flow_adapter.py
RUN /usr/local/bin/python3 /opt/flow_build/apply_flow_adapter.py \
    --orfs-root /opt/flow/OpenROAD-flow-scripts \
    --orfs-root /app/OpenROAD-flow-scripts \
    --manifest /opt/flow/toolchain_manifest.json \
    --fixed-sdc /opt/flow/fixed/ibex_sky130hd.sdc \
    && mkdir -p /app/fixed \
    && cp /opt/flow/fixed/ibex_sky130hd.sdc /app/fixed/ibex_sky130hd.sdc
COPY interface.py config.yaml parameter_domain.json dev_evaluate.py /app/
COPY assets/ /app/assets/
RUN mkdir -p /handout \
    && cp /app/interface.py /handout/interface.py \
    && cp /app/parameter_domain.json /handout/parameter_domain.json

# The public development evaluator runs the identical frozen physical flow;
# development feedback is not imported into the final score-bearing archive.
COPY _task/grader/pipeline/ /opt/flow/dev_evaluator/pipeline/
COPY _task/grader/_handout/parameter_domain.json /opt/flow/dev_evaluator/_handout/parameter_domain.json

COPY build/check_image.py /opt/flow_build/check_image.py
RUN /usr/local/bin/python3 /opt/flow_build/check_image.py \
    && chmod -R a-w /opt/flow /opt/autotuner_legacy /usr/local/lib/managed-python \
    && chmod -R a+rX /opt/flow /opt/autotuner_legacy /usr/local/lib/managed-python
COPY --chown=0:0 --chmod=0444 _task/grader/default_measurement.json /opt/flow/dev_evaluator/default_measurement.json
COPY _task/grader/ /opt/task_grader/
COPY build/check_calibration.py /opt/flow_build/check_calibration.py
RUN chown -R root:root /opt/task_grader && chmod 700 /opt/task_grader \
    && /usr/local/bin/python3 -I -B /opt/flow_build/check_calibration.py \
        --private-dir /opt/task_grader \
        --write-public-config /opt/flow/dev_evaluator/evaluation_config.json \
    && chmod 0444 /opt/flow/dev_evaluator/evaluation_config.json

ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=7200
ARG TASK_AGENT_TIMEOUT_SEC=43200
# Agent /opt is read-only. Apply this runtime cache override after all package
# installation and identity checks so it does not invalidate those build layers.
ENV UV_CACHE_DIR=/tmp/uv-cache \
    TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/usr/local/bin/python3 -I /opt/task_grader/loop_test_cli.py" \
    TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC} \
    TASK_SNAPSHOT_PATHS="interface.py parameter_domain.json config.yaml pyproject.toml uv.lock OpenROAD-flow-scripts/tools/AutoTuner/src assets fixed *.py"

# The runtime target is an operator-only provisional image for a fresh physical
# default measurement. The default final target always requires its qualified
# normalizer to match the actual installed physical evaluator.
FROM runtime AS calibrated
RUN /usr/local/bin/python3 -I -B /opt/flow_build/check_calibration.py

CMD ["bash"]
