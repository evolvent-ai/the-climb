# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS task_data
RUN python -m pip install --no-cache-dir huggingface_hub==0.36.0
COPY download_data.py hf-data.json /build/
RUN --mount=type=secret,id=hf_token,required=true \
    --mount=type=tmpfs,target=/tmp/hf \
    python /build/download_data.py --output /out \
        --token-file /run/secrets/hf_token --cache-dir /tmp/hf

FROM docker.io/pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates bash coreutils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python3 -m pip install --no-cache-dir \
        numpy==1.26.4 \
        pyyaml==6.0.2 \
        packaging==24.2 \
        gemmi==0.7.5 \
        biotite==1.6.0 \
        biotraj==1.2.2 \
        torch-geometric==2.8.0 \
        xxhash==3.8.0 \
        e3nn==0.6.0 \
        opt_einsum_fx==0.1.4 \
        einops==0.8.1 \
        networkx==3.3 \
        scipy==1.13.1 \
        scikit-learn==1.5.2

COPY pyproject.toml uv.lock /app/
COPY config.yaml /app/config.yaml
COPY lib /app/lib
COPY interface.py /app/interface.py
COPY model.py /app/model.py
COPY train.py /app/train.py

# The 2,044-crop corrected RCSB monomer training shard is BAKED into the image.
# Stock Harbor does not materialize `[[inputs]]` descriptors (docs/task_building.md:
# "未来 external input materializer 才会按 [[inputs]] 在这里提供只读 mount"), so the
# previous data_pool mount never appeared and the grader returned reward 0.0.
# Baking a fixed input is the documented route for current canonical tasks, and
# is what model_merge (/models) and constellaration (/data) already do.
#
# Two copies, deliberately:
#   /data/train      root-owned, read-only -- the GRADER's pristine source.
#                    TASK_TRAIN_MOUNT points here, so place_train_shard() copies
#                    hash-verified bytes into the clean retrain tree no matter
#                    what the agent did to its own /app tree.
#   /app/data/train  the AGENT's working copy at the path instruction.md documents.
#                    Agent-writable by design; never read by the grader.
# The shard is the agent-visible split, fetched at its pinned HF revision.
COPY --from=task_data /out/environment/data/train.npz /data/train/train.npz
COPY --from=task_data /out/environment/data/manifest.json /data/train/manifest.json
RUN chown -R root:root /data/train \
 && chmod -R a-w /data/train \
 && chmod -R a+rX /data/train \
 && mkdir -p /app/data/train \
 && cp /data/train/train.npz     /app/data/train/train.npz \
 && cp /data/train/manifest.json /app/data/train/manifest.json \
 && chmod -R a+rX /app/data/train

# Fail the build -- not a scored run -- if the baked shard is not the pinned one.
RUN python3 - <<'PY'
import hashlib, json, pathlib
root = pathlib.Path("/data/train")
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
expected = manifest["train_npz_sha256"]
actual = hashlib.sha256((root / "train.npz").read_bytes()).hexdigest()
assert actual == expected, f"baked train.npz {actual} != manifest pin {expected}"
assert manifest["crops"] == 2044, f"unexpected crop count {manifest['crops']}"
assert manifest["encoding"]["version"] == "single_assembly_polymer_v2"
assert manifest["encoding"]["status"] == "validated"
assert manifest["split"] == "train_public", f"unexpected split {manifest['split']}"
print(f"[build] baked train shard OK: {manifest['crops']} crops, sha256 {actual[:16]}", flush=True)
PY

# An UNTRAINED starter checkpoint is generated so `interface.py --mode check`
# works out of the box. It is a fresh init, not a trained artifact, and the
# verifier retrains from source regardless.
RUN mkdir -p /app/submission && \
    python3 -c "import sys; sys.path.insert(0, '/app'); import model; model.save_starter_checkpoint('/app/submission/model.pt')"

RUN mkdir -p /logs/verifier && chmod 0777 /logs/verifier

RUN python3 -c "import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available())"

RUN python3 /app/interface.py --mode check

# NO `ENV PYTHONPATH=/app`. /app is agent-writable, and both TASK_ORACLE_CMD and
# tests/test.sh invoke the grader as root; PYTHONPATH=/app put that writable tree
# ahead of the stdlib, so an agent-planted /app/numpy.py would execute as uid 0
# inside the grader and could read the hidden holdout at import time -- before
# evaluate._scan_forbidden_source() ever runs. The grader entrypoints below are
# additionally pinned to `-I` (isolated mode: ignores PYTHONPATH/PYTHONHOME, drops
# the user site dir, and does not prepend the script's directory), matching
# tasks/simulation/constellaration/tests/test.sh.
#
# /app stays importable for the AGENT without the env var: WORKDIR is /app, so
# `python /app/interface.py` and `python -m lib.protein_geom.cli` both resolve
# /app through sys.path[0] / cwd in the agent's own shell.

# The interpreter the grader scores with, as an ABSOLUTE path: with `-I` and a
# scrubbed PATH, `python3` must not be resolvable from an agent-influenced PATH.
ENV TASK_PY=/opt/conda/bin/python3
RUN test -x "$TASK_PY" \
 && "$TASK_PY" -I -c "import sys, numpy, torch; print('[build] grader interpreter OK:', sys.executable, 'numpy', numpy.__version__)"

# --- The Climb co-resident loop-test layer (infra/coresident) --------------------
# Harbor builds with context_dir=environment/. When task.toml sets [environment].coresident,
# patched harbor assembles an EPHEMERAL context = environment/ + a fresh _task/ (infra/coresident/
# -> _task/coresident/, ../tests/ -> _task/grader/) just before the build, so the COPYs below resolve.
# No committed _task/, no per-task stage.sh.

# 1. Mechanism + installer (pinned bubblewrap; 4 binaries -> /usr/local/bin; socket+log dirs).
COPY _task/coresident/ /opt/task_infra/
RUN  /opt/task_infra/install.sh

# 2. Grader dir: root-owned, 0700; bwrap overlays a tmpfs over it in the agent jail -> absent.
COPY _task/grader/ /opt/task_grader/
COPY --from=task_data /out/tests/ /opt/task_grader/
RUN  chown -R root:root /opt/task_grader && chmod 700 /opt/task_grader

# 3. Daemon + oracle config. The daemon runs TASK_ORACLE_CMD as root against /app and returns
#    only the last coarse {"scores":{...}} line. This task runs under system python3 (no venv),
#    so `python3` in TASK_ORACLE_CMD is the same interpreter the grader scores with.
ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/opt/conda/bin/python3 -I /opt/task_grader/loop_test_cli.py"

# The grader's pristine, root-owned, read-only copy of the pinned public shard.
# step_2_runner.place_train_shard() reads THIS path (not /app/data/train, which the
# agent owns), hash-checks it against the manifest, and copies it into the clean
# retrain tree -- so the scored retrain always trains on the pinned bytes.
ENV TASK_TRAIN_MOUNT=/data/train

# The scoring device, pinned rather than defaulted. evaluate.py fails closed
# without it ("the scoring device must be pinned explicitly so scores are
# comparable with the signed anchors"), which is why the grader previously
# returned reward 0.0 even once a shard was present. The L1/L2/L3 anchors were
# all signed on GPU (solution/reference.md: "measured on 1x GH200 with
# TASK_EVAL_DEVICE=cuda"), and task.toml requires gpus = 1, so cuda is the only
# value consistent with the signed ladder.
ENV TASK_EVAL_DEVICE=cuda \
    TASK_TRAIN_DEVICE=cuda

# Budgets arrive as build args from task.toml (single source; the ARG defaults
# only cover a manual `docker build`). TASK_ORACLE_TIMEOUT_SEC must exceed the
# retrain wall (TASK_RETRAIN_WALL_SEC, default 5400) or the oracle kills a retrain
# that was still inside its own budget; it is fed from [budgets].oracle_timeout_sec.
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=7200
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

CMD ["bash"]
