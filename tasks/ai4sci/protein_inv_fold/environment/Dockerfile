# Protein data delivery: exact accepted-image bytes at immutable HF revisions.
FROM python:3.12-slim-bookworm AS data
WORKDIR /build
COPY download_data.py hf-data.json /build/
RUN --mount=type=secret,id=hf_token,required=true \
    --mount=type=tmpfs,target=/tmp/hf \
    python /build/download_data.py --output /build/output \
        --token-file /run/secrets/hf_token --cache-dir /tmp/hf
COPY build_data/materialize.py /build/build_data/materialize.py
COPY _task/grader/ladder/spec.json /build/ladder/spec.json
COPY _task/grader/ladder/datesplit_frozen.json /build/ladder/datesplit_frozen.json
COPY _task/grader/contracts/inverse_folding.json /build/contracts/inverse_folding.json
RUN python /build/build_data/materialize.py --out /build/output \
        --spec /build/ladder/spec.json --frozen /build/ladder/datesplit_frozen.json \
        --verify-only \
        --content-manifest /build/output/content_manifests/participant.json \
        --content-manifest /build/output/content_manifests/grader.json

FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git g++ \
        python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

# pyyaml for the GRADER: verify.py reads the signed tests/ladder/l*/meta.yaml
# under system python3 (shared mode runs the verifier in this container).
# NO --break-system-packages: this base ships pip 22.0.2, which predates that
# option (pip 23.0.1) and exits 2 on it. Jammy has no PEP 668 marker either, so
# a plain install is correct here. gaussian_surface_recon uses the same base but
# passes the flag to a separately installed python3.11, whose pip is new enough.
RUN python3 -m pip install --no-cache-dir pyyaml==6.0.2

# --- USalign: the pinned TM-score implementation -----------------------------
# Custom permissive licence (attribution + notices retained); NOT tmtools, which
# is GPL-3.0 and incompatible with redistributing this image.
ARG USALIGN_TAG=20260527
RUN git clone --depth 1 --branch ${USALIGN_TAG} https://github.com/pylelab/USalign.git /tmp/usalign \
    && g++ -O3 -ffast-math -o /usr/local/bin/USalign /tmp/usalign/USalign.cpp \
    && cp /tmp/usalign/LICENSE /usr/local/share/USalign.LICENSE \
    && rm -rf /tmp/usalign \
    && test -x /usr/local/bin/USalign \
    && (/usr/local/bin/USalign -h >/dev/null 2>&1 || test "$?" -eq 1)

# --- MMseqs2: the pinned dedup engine behind the date-split pool -------------
# environment/build_data/prep_datesplit.py shells out to `mmseqs easy-cluster` and
# `mmseqs easy-search` for BOTH redundancy passes that define that pool: the
# within-set 30% clustering and the three-rule vs-train homology filter
# (cov-modes 0 and 2 plus the exact-20-mer sweep). The tool was missing from
# this image entirely, so the build could not re-run the dedup it ships the
# output of. Pinned by release tag AND tarball digest, then asserted against
# the build commit the tag resolves to. MIT, like USalign's terms: safe to
# redistribute in this image.
# NOTE: the avx2 build is used, so the image must be built (and mmseqs run) on
# an AVX2-capable x86_64 host; every H200 host is. Swap to mmseqs-linux-sse41
# with its own digest if that ever stops being true.
ARG MMSEQS_TAG=18-8cc5c
ARG MMSEQS_SHA256=bd9b0234da5949ad528d5b5f9ea4cda9c1e23dce14b46c0791d4d919a76e61ce
ARG MMSEQS_COMMIT=8cc5ce367b5638c4306c2d7cfc652dd099a4643f
RUN curl -fsSL -o /tmp/mmseqs.tar.gz \
        "https://github.com/soedinglab/MMseqs2/releases/download/${MMSEQS_TAG}/mmseqs-linux-avx2.tar.gz" \
    && echo "${MMSEQS_SHA256}  /tmp/mmseqs.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/mmseqs.tar.gz -C /opt \
    && ln -s /opt/mmseqs/bin/mmseqs /usr/local/bin/mmseqs \
    && cp /opt/mmseqs/LICENSE.md /usr/local/share/MMseqs2.LICENSE \
    && rm -f /tmp/mmseqs.tar.gz \
    && test "$(/usr/local/bin/mmseqs version)" = "${MMSEQS_COMMIT}"

# --- the submission environment ---------------------------------------------
# The grader uses this prebuilt venv. /opt is read-only in the agent jail, and
# grading never syncs edited dependency manifests or installs extra packages.
ENV UV_PROJECT_ENVIRONMENT=/opt/pif-venv
ENV TASK_PREBUILT_VENV=/opt/pif-venv
# The managed CPython that uv fetches for the venv must NOT live under /root:
# /root is 0700, and both the agent and every graded candidate run unprivileged,
# so an interpreter whose stdlib sits below /root dies at startup with
# "init_fs_encoding ... No module named 'encodings'" for everyone but root -
# the venv's python is a symlink into the install dir. Keep it under /opt and
# world-readable, like /opt/pif-venv itself.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
RUN python3 -m pip install --no-cache-dir uv==0.9.20

WORKDIR /app
COPY pyproject.toml /app/pyproject.toml
COPY uv.lock /app/uv.lock
# --python 3.12 is REQUIRED, not cosmetic: uv.lock declares requires-python
# ">=3.11" with no upper bound, so uv resolves the newest managed CPython it can
# fetch, while the locked torch==2.5.1+cu124 ships wheels for cp311-cp313 only.
# Left unpinned the build fails with "no source distribution or wheel for the
# current platform" the moment a newer CPython ships.
RUN uv sync --frozen --python 3.12 --project /app \
    && chmod -R o+rX /opt/pif-venv /opt/uv-python \
    && su -s /bin/sh nobody -c "/opt/pif-venv/bin/python -I -c 'import encodings'"
ENV PATH="/opt/pif-venv/bin:${PATH}"
ENV VIRTUAL_ENV=/opt/pif-venv

# --- ESMFold weights: grader-private, including the pretrained ESM-2 tower --
ENV TASK_ESMFOLD_DIR=/opt/task_grader/models/esmfold_v1
ENV TASK_FOLD_SOCK=/run/pif-fold/fold.sock
ENV TASK_USALIGN_BIN=/usr/local/bin/USalign
# /usr/bin/python3 explicitly, NOT bare python3: the ENV PATH above puts the uv
# venv first, and a uv venv ships no pip, so a bare `python3 -m pip` here dies
# with "No module named pip". Everything from this line down that means the
# SYSTEM interpreter must say so absolutely.
# The original immutable HF model stays at its existing external resource name.
RUN /usr/bin/python3 -m pip install --no-cache-dir "huggingface_hub>=0.26"
RUN --mount=type=bind,source=model-files.json,target=/tmp/pif-model-files.json,ro \
    /usr/bin/python3 - <<'PY'
import hashlib, json
from pathlib import Path
from huggingface_hub import snapshot_download
root = Path('/opt/task_grader/models/esmfold_v1')
pin = json.loads(Path('/tmp/pif-model-files.json').read_bytes())
if (pin['repo_id'] != 'facebook/esmfold_v1'
        or pin['revision'] != '75a3841ee059df2bf4d56688166c8fb459ddd97a'
        or len(pin['files']) != 5 or {row['path'] for row in pin['files']} != {
            'config.json', 'pytorch_model.bin', 'special_tokens_map.json', 'tokenizer_config.json', 'vocab.txt'}):
    raise ValueError('ESMFold immutable identity or inventory changed')
snapshot_download(pin['repo_id'], local_dir=str(root), revision=pin['revision'],
                  endpoint='https://huggingface.co',
                  allow_patterns=['*.json','*.txt','*.bin','*.safetensors','*.model'])
for row in pin['files']:
    path = root / row['path']
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    actual = digest.hexdigest()
    if path.is_symlink() or path.stat().st_size != row['bytes'] or actual != row['sha256']:
        raise ValueError('ESMFold accepted-image content mismatch')
PY
RUN chown -R root:root /opt/task_grader \
    && chmod 700 /opt/task_grader \
    && mkdir -p /models /run/pif-fold \
    && chmod 755 /models /run/pif-fold

# --- Pinned training and hidden data ---------------------------------------
# CATH: 16,697 train / 1,529 validation / 1,882 test chains. Date-split: the
# exact 1,000 frozen chains. The data stage checks all four manifest hashes
# and rejects missing/extra structures or held-out chains in the public tree.
COPY --from=data /build/output/cath/data/cath/ /data/cath/
COPY --from=data /build/output/cath/hidden/ /opt/task_grader/hidden/
COPY --from=data /build/output/datesplit/hidden/ /opt/task_grader/hidden_datesplit/
COPY --from=data /build/output/data_build_manifest.json /opt/task_grader/data_build_manifest.json
COPY --from=data /build/output/data_delivery_verification.json /opt/task_grader/data_delivery_verification.json
RUN chmod -R a+rX /data

# --- the agent's editable tree ----------------------------------------------
COPY interface.py /app/interface.py
COPY score_local.py /app/score_local.py
COPY lib/ /app/lib/
COPY config.yaml /app/config.yaml
COPY model.py /app/model.py
COPY train.py /app/train.py
COPY sample.py /app/sample.py

# Build-time sanity: the fixed interface can be imported for its constants
# without executing any submitted code, and the starter exposes both entrypoints.
RUN python3 - <<'PY'
import ast, sys
for path, fn in (("/app/train.py", "train"), ("/app/sample.py", "design")):
    tree = ast.parse(open(path).read())
    if not any(isinstance(n, ast.FunctionDef) and n.name == fn for n in tree.body):
        sys.exit(f"{path} must define {fn}()")
print("starter entrypoints OK")
PY

# --- The Climb co-resident loop-test layer (infra/coresident) --------------
# `climb build-image <task_dir>` stages an ephemeral build context =
# environment/ + a fresh _task/ (infra/coresident/ -> _task/coresident/, ../tests/ ->
# _task/grader/) just before docker build, so these COPYs resolve. No _task/ is ever
# committed, and the explicit per-file COPYs above are the only things that
# populate /app, so the grader never lands there.
COPY _task/coresident/ /opt/task_infra/
RUN  /opt/task_infra/install.sh

COPY _task/grader/ /opt/task_grader/
RUN  chown -R root:root /opt/task_grader && chmod 700 /opt/task_grader
RUN chmod 755 /opt/task_grader/fold_healthcheck.sh

ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="python3 /opt/task_grader/loop_test_cli.py" \
    TASK_HIDDEN_DIR=/opt/task_grader/hidden \
    TASK_HIDDEN_DIR_OOD=/opt/task_grader/hidden_datesplit \
    HANDOUT_DIR=/opt/task_grader/_handout

# The solve-time jail receives public training data and the folding socket,
# never the model directory. Scored training and design calls receive neither.
ENV TASK_BIND_RO="/data/cath /run/pif-fold"

# Submit-time source snapshots: the verifier retrains from source, so only code
# and config need snapshotting - never checkpoints or data.
ENV TASK_SNAPSHOT_PATHS="*.py lib/*.py config.yaml pyproject.toml uv.lock"

# Injected by `climb build-image` from task.toml; the ARG defaults only
# cover a manual docker build.
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=3600
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

CMD ["bash"]
