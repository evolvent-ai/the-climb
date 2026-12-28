# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS task_data
RUN python -m pip install --no-cache-dir huggingface_hub==0.36.0
COPY download_data.py hf-data.json /build/
# The exact training cache exceeds RAM; the downloader removes its disk-backed
# TemporaryDirectory before this layer is committed. The token stays a secret mount.
COPY build/install_kernel_seed.py /build/install_kernel_seed.py
COPY _task/grader/runtime/kernel_seed_manifest.json /build/kernel_seed_manifest.json
RUN --mount=type=secret,id=hf_token,required=true \
    python /build/download_data.py --output /out \
        --token-file /run/secrets/hf_token --cache-dir /tmp \
    && printf '%s\n' \
        '4e6479658b1fed1b1d8a7a13dcb21800d41d04f159836c85e6680fda7f646df4  /build/kernel_seed_manifest.json' \
        | sha256sum --check --strict - \
    && python /build/install_kernel_seed.py --archive /out/seed.tgz \
        --manifest /build/kernel_seed_manifest.json --output /out/kernel_seed \
    && rm /out/seed.tgz

FROM nvidia/cuda:12.8.0-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV TOKENIZERS_PARALLELISM=false
ENV WANDB_MODE=disabled

# uv-managed venv lives at /opt (off /app/.venv) so it never enters the
# source-only scoring copy. torch 2.8.0/cu128 = the environment the reference
# signed reference anchors were measured on.
ENV UV_PROJECT_ENVIRONMENT=/opt/linattn-venv
ENV VIRTUAL_ENV=/opt/linattn-venv
ENV PATH="/opt/linattn-venv/bin:${PATH}"
ENV UV_CACHE_DIR=/opt/uv-cache

# System packages + Python 3.11 (uv builds the venv against this interpreter).
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common gnupg ca-certificates \
        build-essential curl git \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev python3-pip \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir uv==0.9.20 pyyaml==6.0.3

WORKDIR /app

# Manifest first (layer-cache friendly). --frozen: install the lock verbatim,
# no re-resolve. Build fails if a stray /app/.venv is created (env must live
# at /opt so it never enters the source-only scoring copy).
COPY pyproject.toml /app/pyproject.toml
COPY uv.lock /app/uv.lock
RUN mkdir -p /opt/uv-cache
RUN uv sync --frozen \
    && test ! -e /app/.venv \
    && test -d /opt/uv-cache && rm -rf /opt/uv-cache/* \
    && chmod -R a+rX /opt/linattn-venv

# Editable method: climb/mixer.py; declaration: config.yaml.
# Frozen files are listed in task.toml and restored from tests/_handout/.
COPY climb/     /app/climb/
COPY build/ /tmp/task-source-build/
COPY upstream/ /tmp/task-upstream/
RUN python3 /tmp/task-source-build/materialize_upstream.py \
        --source-root /tmp/task-upstream --output /app/vendor \
    && rm -rf /tmp/task-source-build /tmp/task-upstream
COPY interface.py /app/interface.py
COPY config.yaml /app/config.yaml

RUN mkdir -p /logs/verifier

# --- The Climb co-resident loop-test layer -----------------------------
# build-image stages the current repository's infrastructure and this task's
# grader into the ephemeral build context. Neither tree enters /app.
COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
COPY _task/grader/ /opt/task_grader/
COPY --from=task_data --chown=0:0 /out/kernel_seed/ /opt/task_grader/runtime/kernel_seed/
RUN cp -a /app/vendor /opt/task_grader/_handout/vendor
RUN chown -R root:root /opt/task_grader && chmod 700 /opt/task_grader \
    && chmod 755 /opt/task_grader/runtime/python3 \
    && install -m 0755 /opt/task_grader/runtime/task_healthcheck.sh /usr/local/bin/task_healthcheck.sh

# The private prebuilt library artifact is fetched and checked in task_data.
# Every installed cache byte is checked below and checked again, with the
# runtime identity, inside each scoring deadline.
RUN printf '%s\n' \
    '4e6479658b1fed1b1d8a7a13dcb21800d41d04f159836c85e6680fda7f646df4  /opt/task_grader/runtime/kernel_seed_manifest.json' \
    'f8b5ecf0642032f90f635eaa7933c53c26e044988c0fcdff2146e638fb2608bd  /opt/task_grader/runtime/kernel_seed_inputs.py' \
    | sha256sum --check --strict - \
    && /opt/linattn-venv/bin/python -I -c "import hashlib,json,pathlib,stat; runtime=pathlib.Path('/opt/task_grader/runtime'); root=runtime/'kernel_seed'; assert stat.S_ISDIR(root.lstat().st_mode); files=json.loads((runtime/'kernel_seed_manifest.json').read_text())['files']; actual={str(p.relative_to(root)):p for p in root.rglob('*') if not stat.S_ISDIR(p.lstat().st_mode)}; assert len(files)==7060 and set(actual)==set(files); assert all(stat.S_ISREG(p.lstat().st_mode) for p in actual.values()); assert all(hashlib.sha256(p.read_bytes()).hexdigest()==files[name] for name,p in actual.items())"

ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=16200
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_SERVER=/opt/task_infra/reporting/public_rejections_v1.py \
    TASK_PUBLIC_REJECTION_TASK=linear_attention \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_PREBUILT_VENV=/opt/linattn-venv \
    TASK_ORACLE_CMD="/opt/linattn-venv/bin/python -I /opt/task_grader/loop_test_cli.py" \
    TASK_BIND_RO=/data \
    TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

# Source-only snapshots are small; model weights remain in the mounted run
# storage. The final verifier rebuilds from the editable mixer declaration.
ENV TASK_SNAPSHOT_PATHS="climb vendor config.yaml interface.py pyproject.toml uv.lock"

CMD ["bash"]

# Immutable HF training shards, public development and grader-only hidden data.
# Split COPY groups keep normal Docker builds below GHCR layer limits.
COPY --from=task_data /out/fwedu_train/train_f00[0-3]_*.bin /data/fwedu_train/
COPY --from=task_data /out/fwedu_train/train_f00[4-7]_*.bin /data/fwedu_train/
COPY --from=task_data /out/fwedu_train/train_f00[89]_*.bin /data/fwedu_train/
COPY --from=task_data /out/fwedu_train/train_f01[0-3]_*.bin /data/fwedu_train/
COPY --from=task_data /out/fwedu_train/manifest.json /data/fwedu_train/manifest.json

# Pinned private HF development bytes and grader-only evaluation bytes.
COPY --from=task_data --chmod=0644 /out/fineweb_clean/dev.bin /data/eval_fwedu/dev.bin
COPY --from=task_data --chmod=0644 /out/fineweb_clean/dev_meta.json /data/eval_fwedu/dev_meta.json
COPY --from=task_data /out/fineweb_clean/test.bin /hidden/eval_fwedu/test.bin
COPY --from=task_data /out/fineweb_clean/test_meta.json /hidden/eval_fwedu/test_meta.json
# The public development directory must be traversable by the candidate uid.
RUN chmod 0755 /data/eval_fwedu \
    && printf '%s\n' '9e5873da3e5ceb790555f518aeac6f837acbb51579bc39c75a589cab693f0ffa  /data/eval_fwedu/dev.bin' \
    '4329d7dbeda3aadf5234a980de47af50ab7ec6b01bad6ddb1457d208e62b6d9e  /data/eval_fwedu/dev_meta.json' \
    '0e73586061f3c420f8969dc378d0705546ea487edce04d5b5e54a2dbfabebd7d  /hidden/eval_fwedu/test.bin' \
    'd8c0129c893ebeb717e581b2adaedc480abb25172a3d2790ec0ec78e32529993  /hidden/eval_fwedu/test_meta.json' | sha256sum --check --strict -
RUN chown -R root:root /hidden && chmod 700 /hidden
