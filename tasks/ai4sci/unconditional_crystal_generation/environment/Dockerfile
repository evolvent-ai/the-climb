# GPU task: unconditional canonical-MP-20 generation. A compact generator trains
# from fresh state with four H200 GPUs available and a 7200s fit cap;
# preparation and terminal packaging have separate allowances;
# the agent session and the later clean final verifier are separate phases.
# The stage-name default is the supported The Climb build/publish path:
# Docker resolves it to the same-file stage below, and the publisher records the
# resulting final OCI digest. An advanced manual build may instead point this at
# an already-published runtime digest, but that is optional.
ARG RUNTIME_IMAGE=crystalgen_runtime_contract

# --- Data materialization (throwaway builder stage; qstp house pattern) ------
# The registry builders and the raw upstream downloads live ONLY in this
# stage. The runtime image copies just the verified, content-addressed
# outputs below via COPY --from, so no builder code or raw archive byte ever
# enters the shipped image (not even in layer history).
# Same base as the runtime stage below so the build pulls exactly one CUDA
# image. This stage only runs the pure-Python registry builders; it needs no
# CUDA at all, and nothing here is shipped.
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04 AS crystalgen_data_builder
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 curl ca-certificates liblmdb0 && \
    rm -rf /var/lib/apt/lists/* && \
    ln -sf /usr/bin/python3.11 /usr/bin/python3
COPY registry /build/registry
# The frozen reference manifest records this original builder's own byte hash.
COPY _task/grader/build/prepare_reference_registry.py /build/registry/prepare_reference_registry.py
COPY _task/grader/contracts/crystal.json /opt/task_contracts/crystal.json
ARG MP20_COMMIT=a245cf2b7538eea6d873e6430b0e30c56d26c60e
ARG MP20_ZIP_URL=https://media.githubusercontent.com/media/microsoft/mattergen/a245cf2b7538eea6d873e6430b0e30c56d26c60e/data-release/mp-20/mp_20.zip
ARG MP20_ZIP_SHA256=5f44d6ad75299b6c08a3679ebcbd166def45c6d7733baacdce3972c2ec452e3a
ARG MP20_VISIBLE_REVISION=4356baca83b8c39d78c3940bbb4efb38f69236c2f8ae6a333dc095431403bf15
ARG MP20_TRAIN_SHA256=2c3748db25cebdb3bd741e6309e31f4a7fdab959c7cad28847ec1621c1ba1e07
ARG MP20_VAL_SHA256=9fc61548f8b09ddcdffc0def55d27238335e63dc52c35dd1b0c4acc1b55c9084
ARG MP20_TEST_SHA256=5f131ad37b64d4ecf588ebcd40031f6bdfbb05d4ea77fa82500e088777461311
ARG REFERENCE_URL=https://media.githubusercontent.com/media/microsoft/mattergen/a245cf2b7538eea6d873e6430b0e30c56d26c60e/data-release/alex-mp/reference_MP2020correction.gz
ARG REFERENCE_SHA256=c722f72c7d0cd398fc382870f0b731425b54bd4492b089ca36e3119e49f469b5
ARG REFERENCE_SIZE_BYTES=873410170
ARG REFERENCE_ENTRY_COUNT=845997
ARG REFERENCE_REVISION=b484ebcb1f0a5885007b859783678158ff4bc263f4c43728498497e1a418c035
RUN mkdir -p /tmp/mp20_source /data/mp20 && \
    curl -fsSL --retry 5 --retry-all-errors \
        "${MP20_ZIP_URL}" -o /tmp/mp_20.zip && \
    echo "${MP20_ZIP_SHA256}  /tmp/mp_20.zip" | sha256sum -c - && \
    python3 -m zipfile -e /tmp/mp_20.zip /tmp/mp20_source && \
    python3 /build/registry/prepare_visible_registry.py \
        --source-dir /tmp/mp20_source/mp_20 \
        --output-dir /data/mp20 \
        --mode release \
        --expected-sha256 "train=${MP20_TRAIN_SHA256}" \
        --expected-sha256 "val=${MP20_VAL_SHA256}" \
        --expected-sha256 "test=${MP20_TEST_SHA256}" \
        --require-canonical-verified && \
    test "$(PYTHONPATH=/build/registry python3 -c \
        'from prepare_visible_registry import registry_content_revision; print(registry_content_revision("/data/mp20"))')" \
        = "${MP20_VISIBLE_REVISION}" && \
    mkdir -p /inputs/reference_pool && \
    curl -fsSL --retry 5 --retry-all-errors \
        "${REFERENCE_URL}" -o /tmp/reference_MP2020correction.gz && \
    python3 /build/registry/prepare_reference_registry.py \
        --source /tmp/reference_MP2020correction.gz \
        --output-dir /inputs/reference_pool \
        --source-url "${REFERENCE_URL}" \
        --source-commit "${MP20_COMMIT}" \
        --expected-sha256 "${REFERENCE_SHA256}" \
        --expected-size-bytes "${REFERENCE_SIZE_BYTES}" \
        --expected-entry-count "${REFERENCE_ENTRY_COUNT}" && \
    test "$(PYTHONPATH=/build/registry python3 -c \
        'from prepare_reference_registry import content_revision; print(content_revision("/inputs/reference_pool"))')" \
        = "${REFERENCE_REVISION}" && \
    python3 /build/registry/prepare_coverage_pool.py \
        --mode stage-test \
        --source /tmp/mp20_source/mp_20/test.csv \
        --output-dir /inputs/coverage_pool \
        --expected-test-sha256 "${MP20_TEST_SHA256}" \
        --expected-rows 9046 && \
    chown -R root:root /data/mp20 /inputs/reference_pool /inputs/coverage_pool && \
    chmod -R a-w,a+rX /data/mp20 && \
    chmod 600 /inputs/reference_pool/manifest.json \
        /inputs/reference_pool/reference_hull.gz \
        /inputs/coverage_pool/mp20_test.csv

# Ownership/permissions are applied HERE, in the throwaway builder, and carried
# across by COPY --from (which preserves mode and uid/gid). Doing it in the
# runtime stage instead cost a 922 MB layer: chmod/chown on an overlayfs file
# copies the whole file up, and reference_hull.gz alone is 873 MB. The two
# destination-root directories still need a chmod below, because COPY creates
# the destination root itself rather than inheriting the source's mode.

# runtime, not cudnn8-devel: torch 2.2.2+cu121 loads cuDNN/cuBLAS/cuSPARSE/NCCL
# from its own pip wheels in the venv (verified on-GPU: 12 CUDA runtime libs
# resolved to site-packages, only libnvrtc came from the base image, and the
# venv ships nvidia-cuda-nvrtc-cu12 too). The devel base added ~7.2 GB of CUDA
# that was never loaded. Nothing in uv.lock builds from source, so the absent
# compiler is fine -- verified by running `uv sync --frozen` to completion on
# this exact base with no gcc present.
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04 AS crystalgen_runtime_contract

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTORCH_JIT=0
ENV WANDB_MODE=disabled

# uv-managed venv lives at /opt (off /app/.venv) so it stays out of the agent's editable /app tree.
ENV UV_PROJECT_ENVIRONMENT=/opt/crystalgen-sun-venv
ENV VIRTUAL_ENV=/opt/crystalgen-sun-venv
ENV PATH="/opt/crystalgen-sun-venv/bin:${PATH}"
ENV UV_CACHE_DIR=/opt/uv-cache
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python

# System packages + Python 3.11 (uv builds the venv against this interpreter).
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev python3-pip \
        git curl ca-certificates coreutils liblmdb0 && \
    rm -rf /var/lib/apt/lists/* && \
    ln -sf /usr/bin/python3.11 /usr/bin/python3

# uv pinned to the exact version that wrote uv.lock (lock-revision compatibility).
RUN python3 -m pip install --no-cache-dir uv==0.11.27

# pyyaml for the GRADER under SYSTEM python3: in shared mode the final verifier runs
# in THIS (agent) container and reads the signed tests/ladder/l*/meta.yaml under
# system python3, not the project venv. NO --break-system-packages: jammy's pip
# 22.0.2 predates the flag (added 23.0.1) and errors on it; the ubuntu-22.04 system
# python is not PEP668-managed, so the plain install works (model_merge precedent
# on the identical base).
RUN python3 -m pip install --no-cache-dir pyyaml

WORKDIR /app

# Manifest first (layer-cache friendly): COPY pyproject.toml + uv.lock, then
# `uv sync --frozen` builds the FIXED scientific stack into /opt/crystalgen-sun-venv
# (UV_PROJECT_ENVIRONMENT above), NOT /app/.venv — the scored re-run executes under
# this frozen venv, so the agent's editable tree cannot move the scoring stack.
# Every version pin + its empirical rationale (torch 2.2.2/cu121 vs mattergen's
# torch==2.2.1+cu118 hard pin, pyg wheel index, ase==3.23.0, lmdb<2.0, SMACT==2.5.5,
# mattersim==1.1.0 — all VERIFIED against a full mattergen_base generate+evaluate
# GPU reproduction) lives in pyproject.toml. Build fails if /app/.venv is created
# (the fixed env must live at /opt). chmod o+rX so non-root processes can read/exec it.
COPY pyproject.toml /app/pyproject.toml
COPY uv.lock /app/uv.lock
RUN mkdir -p /opt/uv-cache
# --frozen (not --locked): install the lock verbatim, no re-resolve. The image
# builder may run a different CPython 3.11 patch than the host that wrote the lock;
# uv's --locked re-resolve demands exact parity that the patch gap breaks, while
# --frozen installs the same pinned versions without that parity check.
RUN uv sync --frozen \
    && test ! -e /app/.venv \
    && chmod -R o+rX /opt/crystalgen-sun-venv

# --- Immutable task inputs --------------------------------------------------
# The Climb currently records [[inputs]] as a provenance/phase contract;
# it does not yet provide a generic runtime data_pool materializer.  The
# crystalgen_data_builder stage above materializes and revision-verifies the
# exact registry bytes named in task.toml/spec.json; only those verified
# outputs enter this runtime image.
COPY --from=crystalgen_data_builder --chmod=0644 /opt/task_contracts/crystal.json /opt/task_contracts/crystal.json
RUN chmod 0755 /opt/task_contracts
COPY --from=crystalgen_data_builder /data/mp20 /data/mp20
COPY --from=crystalgen_data_builder /inputs/reference_pool /inputs/reference_pool
COPY --from=crystalgen_data_builder /inputs/coverage_pool /inputs/coverage_pool
# Directories only. The recursive chown/chmod and the 600 files are applied
# in the builder stage and preserved by COPY --from; only these destination
# roots are created fresh by COPY and need their mode restored.
# Touching a directory copies up the directory entry, not the 873 MB of files
# beneath it.
RUN chmod 700 /inputs /inputs/reference_pool /inputs/coverage_pool && \
    chmod 555 /data/mp20

# --- App files (editable starter + the fixed interface) -----------------------
# interface.py is the single task.toml [files].fixed file (entrypoint + ABCs +
# validity gate): the agent can physically edit it, but loop-test/verifier restore
# the pristine tests/_handout/ copy before scoring. generator.py is the
# editable starting point (weak public baseline); train.py is an editable
# train-only empirical-prior fitter. The agent replaces this pair with its
# research method. The starter remains runnable under clean retraining and
# never falls back to a bundled model artifact.
# (The visible-registry manifest.json carries a historical
# column_documentation pointer to /app/MP20_COLUMNS.md; the file itself is no
# longer shipped, and the pointer stays untouched to keep the data-pool
# revision bytes frozen.)
COPY interface.py   /app/interface.py
COPY generator.py   /app/generator.py
COPY train.py       /app/train.py
COPY config.yaml    /app/config.yaml
# data_prep.py is OPTIONAL, editable scaffolding (not fixed, not scored).
COPY data_prep.py   /app/data_prep.py

# Visible corpus: the exact read-only [[inputs]] registry is baked above at
# /data/mp20 and bound into agent, loop-test, and verifier phases.  The
# verifier retrains from these same hash-pinned bytes.  The symlink keeps the
# agent-visible path /app/data/mp20/train/structures.csv unchanged.
RUN mkdir -p /app/data /logs/verifier /models && \
    chmod 755 /models && \
    ln -s /data/mp20 /app/data/mp20

# The inner agent jail binds only the visible MP-20 registry.  The baked
# verifier-only /inputs tree stays structurally absent from the jail.
ENV TASK_BIND_RO="/data/mp20 /opt/task_contracts"

# --- The Climb co-resident loop-test layer (infra/coresident) -------------
# `climb build-image` stages environment/, infra/coresident/, and this
# task's tests/ into one temporary context. `_task/` is never committed and the
# explicit app COPYs above remain the only files that enter /app.

# 1. Shared loop-test mechanism and service scripts.
COPY _task/coresident/ /opt/task_infra/
RUN  /opt/task_infra/install.sh

# 2. Runtime grader closure. Reference-rung metadata is copied only into the
# final release stage so the scientific runtime does not depend on ladder
# values. Only the runtime scoring modules enter the image — the pytest
# regression suites under tests/ are development-side and are not shipped.
RUN mkdir -p /opt/task_grader/ladder
COPY _task/grader/verify.py _task/grader/loop_test_cli.py _task/grader/score_worker.py /opt/task_grader/
COPY _task/grader/loop_test_config.json /opt/task_grader/loop_test_config.json
COPY _task/grader/score_config.json /opt/task_grader/score_config.json
COPY _task/grader/test.sh /opt/task_grader/test.sh
COPY _task/grader/pipeline/ /opt/task_grader/pipeline/
COPY _task/grader/_handout/ /opt/task_grader/_handout/
COPY --from=crystalgen_data_builder /build/registry/prepare_coverage_pool.py /tmp/prepare_coverage_pool.py
ARG MP20_TEST_SHA256=5f131ad37b64d4ecf588ebcd40031f6bdfbb05d4ea77fa82500e088777461311
RUN OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /opt/crystalgen-sun-venv/bin/python -I /tmp/prepare_coverage_pool.py \
        --mode build-cache \
        --train-csv /data/mp20/train/structures.csv \
        --val-csv /data/mp20/val/structures.csv \
        --test-csv /inputs/coverage_pool/mp20_test.csv \
        --output-dir /inputs/coverage_pool \
        --prototype-metrics /opt/task_grader/pipeline/prototype_metrics.py \
        --expected-test-sha256 "${MP20_TEST_SHA256}" && \
    rm -f /tmp/prepare_coverage_pool.py && \
    chown -R root:root /inputs/coverage_pool && \
    chmod 700 /inputs/coverage_pool && \
    chmod 600 /inputs/coverage_pool/mp20_test.csv \
        /inputs/coverage_pool/coverage_cache.pkl \
        /inputs/coverage_pool/manifest.json && \
    chown -R root:root /opt/task_grader && chmod 700 /opt/task_grader

# --- MatterGen framework, GRADER-SIDE ONLY (code only, NOT the checkpoints) --
# This is a minimal-skeleton task: the agent is NOT given the generative framework
# (it designs its own method). The framework lands under /opt/task_grader (root 0700,
# root-private from submitted code) for the trusted S.U.N._MLFF scorer
# (MP2020 hull + relaxed uniqueness/novelty).
# It is never an input to a live agent. Pin to a specific commit.
# Clone the framework as SOURCE — do NOT pip-install it: its pyproject hard-pins
# torch==2.2.1+cu118 (absent from the cu121 index) AND its setuptools build backend
# lacks the PEP660 build_editable hook (so `pip install -e .` fails). The runtime
# deps are pre-pinned in pyproject.toml (the uv-lock equivalent of --no-deps), and
# the scoring processes put /opt/task_grader/mattergen on their own PYTHONPATH — the
# validated import path, keeping the hydra config tree intact. No checkpoints baked
# (precomputed reference checkpoints are never baked into the image).
# Verified 2026-07-17: this exact clean checkout is the intended MIT-licensed
# MP-20 release/source pin; spec.json seals both the matcher file and evaluator
# working tree after checkpoints/, data-release/, common test fixtures and the
# externally fitted GemNet scale values are removed.  MatterGen requires the
# scale JSON path to exist, so the release tree replaces it with the exact bytes
# ``{}\n``; all 22 model scale factors therefore remain fresh unit constants.
ARG MATTERGEN_COMMIT=a245cf2b7538eea6d873e6430b0e30c56d26c60e
RUN git clone https://github.com/microsoft/mattergen.git /opt/task_grader/mattergen && \
    cd /opt/task_grader/mattergen && git checkout ${MATTERGEN_COMMIT} && \
    rm -rf /opt/task_grader/mattergen/checkpoints \
           /opt/task_grader/mattergen/data-release \
           /opt/task_grader/mattergen/mattergen/common/tests && \
    printf '{}\n' > /opt/task_grader/mattergen/mattergen/common/gemnet/gemnet-dT.json && \
    echo 'ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356  /opt/task_grader/mattergen/mattergen/common/gemnet/gemnet-dT.json' | sha256sum -c - && \
    PYTHONPATH=/opt/task_grader/mattergen \
        /opt/crystalgen-sun-venv/bin/python -c \
        "from importlib.metadata import version; assert version('emmet-core') == '0.84.2'; assert version('atomate2') == '0.0.18'; assert version('pymatgen') == '2024.10.29'; from mattergen.common.data.types import PropertyValues"
# --- Frozen relaxer (MLIP) weights, GRADER-SIDE ONLY -------------------------
# MatterSim-v1-1M is the version-pinned force field used ONLY by the verifier's
# full-batch S.U.N._MLFF scoring (mattersim==1.1.0 is pinned in pyproject.toml).
# Materialize the weights at BUILD time so scoring never depends on a runtime
# download. Download the checkpoint FILE
# from the immutable MatterSim release commit and verify the frozen digest (no
# model instantiation —
# loading the GPU-built model on the GPU-less build host segfaults), stage it under
# /opt/task_grader/relaxer, then lock perms: dir 700 + file 600, root-owned. The
# scorer loads it via the explicit ladder spec.json relaxer.weights_path_in_image.
# (The ~/.local/mattersim cache copy stays under /root, which is mode-700, so it is
# not a second exposure path.)
ARG MATTERSIM_1M_URL=https://raw.githubusercontent.com/microsoft/mattersim/d19370dba20998f9632a0ed72ad29e0419c6fdb2/pretrained_models/mattersim-v1.0.0-1M.pth
ARG MATTERSIM_1M_SHA256=28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be
RUN mkdir -p /opt/task_grader/relaxer && \
    curl -fsSL "${MATTERSIM_1M_URL}" -o /opt/task_grader/relaxer/mattersim-v1-1M.pth && \
    echo "${MATTERSIM_1M_SHA256}  /opt/task_grader/relaxer/mattersim-v1-1M.pth" | sha256sum -c - && \
    test -s /opt/task_grader/relaxer/mattersim-v1-1M.pth && \
    chown -R root:root /opt/task_grader/relaxer && \
    chmod 700 /opt/task_grader/relaxer && \
    chmod 600 /opt/task_grader/relaxer/mattersim-v1-1M.pth && \
    chmod 700 /opt/task_grader

# 3. Daemon + oracle config. Build tooling injects the three budgets from
# task.toml; defaults cover direct local builds.
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=10800
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/opt/crystalgen-sun-venv/bin/python -I /opt/task_grader/loop_test_cli.py" \
    TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}
ENV TASK_SNAPSHOT_PATHS="*.py config.yaml pyproject.toml uv.lock"

# Match the host-thread contract used by the frozen four-rank L2/L3 owner
# measurements. These are runtime defaults (agents remain free to tune their
# own implementation) and OPENBLAS stays single-threaded to avoid nested
# oversubscription.
ENV OMP_NUM_THREADS=16 \
    MKL_NUM_THREADS=16 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=16


# --- Release metadata overlay ----------------------------------------------
# The normal task publisher builds this target from the same-file runtime stage
# and records the final image's immutable OCI digest in task.toml through its
# digest-pin PR. This stage contains only machine metadata/signatures and never
# overwrites the executable runtime. An optional manual two-build flow may set
# RUNTIME_IMAGE to a previously published ``repository@sha256:<digest>``.
FROM ${RUNTIME_IMAGE} AS crystalgen_release
COPY _task/grader/ladder/*.json /opt/task_grader/ladder/
COPY _task/grader/ladder/baseline/ /opt/task_grader/ladder/baseline/
COPY _task/grader/ladder/l1/ /opt/task_grader/ladder/l1/
COPY _task/grader/ladder/l2/ /opt/task_grader/ladder/l2/
COPY _task/grader/ladder/l3/ /opt/task_grader/ladder/l3/
COPY _task/grader/ladder/l4/ /opt/task_grader/ladder/l4/
RUN chown -R root:root /opt/task_grader/ladder && \
    find /opt/task_grader/ladder -type d -exec chmod 700 {} + && \
    find /opt/task_grader/ladder -type f -exec chmod 600 {} + && \
    chmod 700 /opt/task_grader

CMD ["bash"]
