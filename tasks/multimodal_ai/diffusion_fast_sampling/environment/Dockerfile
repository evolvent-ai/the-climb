# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS task_data
RUN python -m pip install --no-cache-dir huggingface_hub==0.36.0
COPY download_data.py hf-data.json /build/
RUN --mount=type=secret,id=hf_token,required=true \
    --mount=type=tmpfs,target=/tmp/hf \
    python /build/download_data.py --output /out \
        --token-file /run/secrets/hf_token --cache-dir /tmp/hf

# AGENT image for the TRAINING-FREE few-step FLOW-sampling benchmark. The agent ships
# generator.py (+ optional .py sidecars) ONLY -- a timestep-schedule / ODE-solver design over the
# teacher's velocity field, NO trained weights. This image is the agent HANDOUT mounted at /app;
# it BAKES everything the SOLVE needs ([internet].agent = true -- the agent may also research online):
#   * SiT-XL/2 (ImageNet-256, class-conditional, latent) frozen FLOW teacher  -> teacher/
#   * SD-VAE (stabilityai/sd-vae-ft-mse) latent->pixel decoder                 -> teacher/hf_home
#   * official inception-2015-12-05 FID detector + a calib proxy reference     -> fid/
# The hidden OFFICIAL FID reference is NOT in the agent-visible /app: it is baked grader-only at
# /opt/task_grader (root:0700, bwrap-masked from the jailed agent -- co-resident layer below), the SAME
# image the shared verifier scores from. The core rule -- no PRE-MADE few-step / one-step generative
# network -- is enforced at the SCORED WORKER (deprivileged re-run over the parent-counted teacher),
# not by cutting internet at solve.
#
# Base = CUDA *devel* (ships nvcc + headers): the official Inception detector (fid/inception.pkl)
# is a StyleGAN-lineage pickle unpickled through torch_utils.persistence (fid/_lib), which can JIT
# native torch_utils ops at load. Python 3.11.
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common ca-certificates curl gnupg \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3.11-venv \
        build-essential git ninja-build \
        libglib2.0-0 libsm6 libxrender1 libxext6 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && rm -rf /var/lib/apt/lists/*

# The candidate owns /app/.venv and may add packages during research. Trusted teacher/FID,
# oracle and final-verifier code use a separate protected installation of the same frozen stack.
# torch/torchvision are the cu124 wheels pinned via the pytorch index. `uv sync --frozen` installs the
# lock verbatim (no re-resolve). Putting the venv first on PATH makes `python`/`python3` the venv interpreter.
RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11 \
    && python3.11 -m pip install --no-cache-dir uv==0.11.6
ENV UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_CACHE_DIR=/opt/uv-cache \
    VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:${PATH}"

WORKDIR /app
# Manifest first (layer-cache friendly): the inference stack only rebuilds when these change.
COPY pyproject.toml /app/pyproject.toml
COPY uv.lock        /app/uv.lock
# Build the WRITABLE agent venv at /app/.venv, then chmod o+rX so a deprivileged scoring worker
# can read/exec it regardless of uid. The agent runs as outer root (canonical model) and owns
# /app implicitly, so it can `uv add` mid-run without any chown.
RUN uv sync --frozen \
    && test -d /app/.venv \
    && chmod -R o+rX /app/.venv \
    && UV_PROJECT_ENVIRONMENT=/opt/diffusion-grader-venv \
       VIRTUAL_ENV=/opt/diffusion-grader-venv uv sync --frozen --python /usr/bin/python3.11 --link-mode copy \
    && chmod -R o+rX /opt/diffusion-grader-venv \
    && rm -rf /opt/uv-cache

# --- OFFLINE SD-VAE load. vae.load_vae(pretrained=True) calls AutoencoderKL.from_pretrained(
# "stabilityai/sd-vae-ft-mse"), which would normally hit huggingface.co. HF_HOME pins the cache to the
# snapshot the BUILD-TIME fetch writes below; HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are set only AFTER
# that fetch (the fetch itself needs HF ONLINE), so the agent's RUNTIME from_pretrained then resolves
# locally with NO network. The snapshot is fetched inline at build (below); the maintainer recipe +
# provenance pins it mirrors live in scripts/multimodal_ai/diffusion_fast_sampling/DATA.md + task.toml [[inputs]]. ---
ENV HF_HOME=/app/teacher/hf_home


# --- Handout. The SUBMISSION is generator.py (the public Euler baseline the agent rewrites) plus
# any .py sidecars the agent adds; training-free => no network.json / student weights. interface.py
# is the FIXED grader-facing harness: the agent may READ it to see exactly how sample() is invoked
# AND run it directly (`python3 interface.py`) for a local FID-proxy + NFE self-check -- the same
# load->run->FID path the verifier uses, tracking-but-not-matching the hidden FID. The verifier
# restores the original interface.py before scoring, so editing it only breaks local runs. ---
COPY generator.py        /app/generator.py
COPY interface.py        /app/interface.py
# Frozen FLOW teacher + SD-VAE decoder + FID machinery. COPY brings only the VENDORED CODE
# (teacher/{sit,vae}.py + _sit_lib + manifest.json; fid/fid_inception.py + _lib) plus the small
# generated calib proxy stats -- the heavy artifacts (SiT ckpt, hf_home VAE snapshot, inception.pkl)
# are .dockerignore'd OUT of the context and FETCHED at build below, so a fresh clone carries no
# multi-GB blobs. All /app copies are readable by the agent for local self-eval; the AUTHORITATIVE
# scoring (verifier + loop-test, both co-resident in THIS container) runs off the OWN trusted root:0700
# copies under /opt/task_grader/assets (cp'd from these /app copies at build, below), so tampering with
# the /app copies during the solve cannot affect the score.
COPY teacher /app/teacher
COPY fid     /app/fid

# --- BUILD-TIME artifact fetch (inline; no staged script, no _fetch/). Pull the heavy public
# artifacts straight into the image and sha256-verify the two byte-pinned FILES against the
# task.toml [[inputs]] pins -- `sha256sum -c` exits nonzero on mismatch, so a wrong/poisoned byte
# stream HARD-FAILS the build. The SD-VAE download and runtime loader use the same
# immutable HF commit, so the cached snapshot resolves OFFLINE without refs/main.
# curl + sha256sum ship in the
# base image; `python` is the venv interpreter (huggingface_hub is a pinned dep). HF must be ONLINE
# here, so HF_HUB_OFFLINE is set only AFTERWARDS. Maintainer fetch recipe: scripts/multimodal_ai/diffusion_fast_sampling/DATA.md. ---
# SiT-XL/2 frozen FLOW teacher (~2.5 GB; provenance = willisma/SiT @ cbde832). Fetched from the
# ModelScope mirror (AI-ModelScope/SiT-XL-2-256): the upstream Dropbox release link went 404 on
# 2026-07-11 (dead from every network we tried). The sha256 gate below is the trust anchor -- the
# mirror's bytes are pin-identical, so the source swap changes nothing (HTML/partial -> sha
# mismatch -> fail). Upstream link history: scripts/multimodal_ai/diffusion_fast_sampling/DATA.md.
RUN curl -fSL --retry 3 --retry-delay 2 \
        "https://modelscope.cn/models/AI-ModelScope/SiT-XL-2-256/resolve/master/SiT-XL-2-256.pt" \
        -o /app/teacher/SiT-XL-2-256x256.pt \
 && echo "e645b5cd82d1d645cfd9b7c96041b56b2a0aa61faed90c0869e79be02ab55aca  /app/teacher/SiT-XL-2-256x256.pt" | sha256sum -c -
# `climb build-image` forwards HF_ENDPOINT from the caller's env when it is set; unset means
# canonical huggingface.co. Declared once here and referenced by every HF fetch below -- without it
# these fetches die on repeated us.aws.cdn.hf.co read timeouts from a host far from the CDN, which is
# what the retry loops were papering over. Same convention as the sibling multimodal_ai tasks.
ARG HF_ENDPOINT=https://huggingface.co
# SD-VAE latent->pixel decoder (~670 MB), pinned to task.toml's immutable commit.
# 8-attempt loop (same as generalizable_iqa): each retry re-signs the presigned CDN URLs and
# resumes partial files, riding out expiry-class failures a single client retry cannot.
RUN ok=0; for i in 1 2 3 4 5 6 7 8; do \
      HF_ENDPOINT="$HF_ENDPOINT" HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ETAG_TIMEOUT=30 HF_HUB_DISABLE_XET=1 python -c "from huggingface_hub import snapshot_download; snapshot_download('stabilityai/sd-vae-ft-mse', revision='31f26fdeee1355a5c34592e401dd41e45d25a493', cache_dir='/app/teacher/hf_home/hub')" && ok=1 && break; \
      echo "[fetch] sd-vae attempt $i failed; retrying" >&2; sleep 15; \
    done; test "$ok" = 1
# Official inception-2015-12-05 FID detector (~91 MB; NVIDIA NGC, StyleGAN/EDM lineage).
RUN curl -fSL --retry 3 --retry-delay 2 \
        "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/inception-2015-12-05.pkl" \
        -o /app/fid/inception.pkl \
 && echo "a31bd1d4522101109044ec28621a5fcb591ed6115e0d58104fc013fa01ef94f7  /app/fid/inception.pkl" | sha256sum -c -
# Install the byte-verified calibration input from the private data stage.
COPY --from=task_data /out/calib/ /app/fid/calib/
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# --- The Climb co-resident loop-test layer (infra/coresident) -------------
# Mid-run black-box feedback in the AGENT's OWN container. With [environment].coresident = true,
# harbor assembles the build context just before the build: environment/ + a FRESH _task/ (repo
# infra/coresident/ -> _task/coresident/, this task's ../tests/ -> _task/grader/), so the COPYs below
# resolve. No committed _task/, no per-task stage.sh -- tests/ is read fresh at build, so it cannot go
# stale. _task/ is build context ONLY; /app stays the sole agent-visible tree. The daemon is started by
# [environment.healthcheck]; the agent's main process is jailed by [agent].launch_wrapper.

# 1. The mechanism + its installer. install.sh does the imperative setup (pinned bubblewrap; the four
#    binaries -> /usr/local/bin world-exec; the daemon's socket + log dirs) so this stays two lines.
COPY _task/coresident/ /opt/task_infra/
RUN  /opt/task_infra/install.sh

# 2. Grader dir: root:0700, holds this task's tests/ (= _task/grader/) -- the grader code + the SIGNED
#    rung constants in ladder/l*/meta.yaml. The hidden FID reference and the trusted
#    teacher/VAE/detector are fetched or copied into this directory below. Since 2026-07-28
#    the rung SOURCE is not here either -- ladder_mode=precomputed never re-runs a rung, so the
#    tests/_solution mirror was removed. Never bound into the jail; bwrap tmpfs-overlays
#    /opt/task_grader -> the hidden ref AND the signed anchors are structurally absent to the jailed
#    agent. (The teacher is ALSO in /app/teacher -- PROVIDED, not secret; the SECRET is the hidden
#    ref + the anchor values.)
COPY --chown=0:0 _task/grader/ /opt/task_grader/
# The scoring worker imports the TRUSTED fixed interface.py from the root:0700 grader dir. Bake a
# world-READABLE trusted copy OUTSIDE the grader at /opt/interface.py (root:0644) so the worker resolves
# it (INTERFACE_PY below) without binding the grader dir. interface.py is the PUBLIC fixed harness (the
# agent already has /app/interface.py), so exposing it read-only leaks nothing.
RUN chmod 700 /opt/task_grader \
 && install -m 0644 /opt/task_grader/_handout/interface.py /opt/interface.py

# Trusted teacher/VAE/detector for the scorer: cp the build-fetched + sha256-verified /app tree into
# the root:0700 grader dir (one download, two copies -- NOT a second fetch). /app is still root-owned
# here (the chown to agent is the final layer), so the /opt copies stay root-owned and the 700 parent
# keeps the jailed agent out. This is what makes a /app tamper during the solve unable to move the score.
# mkdir -p, NOT an implicit dependency on COPY: until 2026-07-28 `assets/` arrived inside
# _task/grader/ because tests/assets/ held one tracked file (pool_meta.json, which nothing read).
# Deleting that file deleted the directory from git, and this cp lost its destination -- a build
# break with no source-level connection to the file that was removed. Create the dir explicitly so
# the grader layout does not depend on what happens to be committed under tests/.
RUN mkdir -p /opt/task_grader/assets \
 && cp -a /app/teacher /opt/task_grader/assets/teacher \
 && cp -a /app/fid     /opt/task_grader/assets/fid
# Hidden references retain their original grader-only destination.
COPY --from=task_data /out/hidden/ /opt/task_grader/assets/hidden/

# Daemon + oracle config. The daemon (loop_test_server.py) serves the `loop-test` submit/status budget over
# a UNIX SOCKET (TASK_SOCK); per `submit` it runs TASK_ORACLE_CMD as root and passes through ONLY the
# backend's last {"scores":{...}} stdout line. The diffusion oracle (loop_test_cli.py) calls the SAME
# verify.py::measure() the verifier calls, at the FULL evaluation N -- re-running
# the agent's generator.py over the parent-counted teacher -- and returns the metric-level map
# {fid, valid, nfe_ok, memorization_ok} (no benchmark-layer keys; agent-visible-surface rule). It
# reads the TRUSTED teacher/VAE/detector + hidden ref from INSIDE the grader dir (env paths below);
# nothing secret is read from agent /app.
# Native control commands start before test.sh can sanitize their environment.
# Agent login shells restore VIRTUAL_ENV=/app/.venv through the existing profile hook.
ENV PATH="/opt/diffusion-grader-venv/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/opt/diffusion-grader-venv/bin/python3 -I /opt/task_grader/loop_test_cli.py" \
    TASK_PREBUILT_VENV=/opt/diffusion-grader-venv \
    TASK_REFERENCE_PYTHON=/opt/diffusion-grader-venv/bin/python3 \
    HANDOUT_DIR=/opt/task_grader/_handout \
    ORIG_DIR=/opt/task_grader/assets/hidden \
    TEACHER_DIR=/opt/task_grader/assets/teacher \
    DETECTOR_PKL=/opt/task_grader/assets/fid/inception.pkl \
    FID_LIB=/opt/task_grader/assets/fid/_lib \
    VAE_CACHE=/opt/task_grader/assets/teacher/hf_home/hub \
    MANIFEST=/opt/task_grader/assets/teacher/manifest.json \
    INTERFACE_PY=/opt/interface.py
# Budget from task.toml [budgets].max_tests (the daemon enforces it in-memory). NEAR-EXACT loop-test: the
# full n_samples_fid / fid_infinity_reps live in spec.json test_oracle (== the verifier; loop_test_cli
# passes them to the scorer), so each call is a full-N agent re-run -> small budget.
# Single-sourced: `climb build-image` injects --build-arg TASK_MAX_TESTS from task.toml
# [budgets].max_tests; the ARG default below covers manual/Modal builds and MUST match task.toml.
ARG TASK_MAX_TESTS=10
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS}
# Same pattern for TASK_AGENT_TIMEOUT_SEC (from [agent].timeout_sec): the deadline of the in-jail
# auto-resume loop (climb_bench.resume re-launches a crashed agent CLI until this budget is spent).
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}
# Submit-time source snapshots (loop_test_server.py): everything the verifier re-run reads from /app --
# generator.py + its .py sidecars (interface.py is restored from the handout anyway). No teacher/fid
# assets: the grader owns trusted copies. Blind spot: /app/.venv is not snapshotted -- a wrecked venv
# is not restorable.
ENV TASK_SNAPSHOT_PATHS="*.py"
# Hang backstop: if a single loop-test oracle call wedges (e.g. the agent's sampler deadlocks on the GPU),
# the daemon kills its whole process group after this many seconds (start_new_session + _kill_group ->
# the scorer AND its scored worker die, so the GPU memory is reclaimed) and returns oracle_timeout.
# Without it, one stuck call would pin GPU memory for the rest of the solve. A near-exact full-N call
# runs ~30-45 min, so this (90 min) is set well above that -- it only ever fires on a genuine hang.
# Single-sourced: `climb build-image` injects it from task.toml [budgets].oracle_timeout_sec;
# the ARG default below covers manual builds and MUST match task.toml.
ARG TASK_ORACLE_TIMEOUT_SEC=5400
ENV TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC}
# Co-resident jail binds (bwrap_launch.sh reads TASK_BIND_RW, bound AFTER the jail's --tmpfs /tmp so
# they are NOT masked): external CLI agents (codex/terminus/claude_code) install node/nvm under the
# agent HOME, write logs to /logs, and stage their home+secrets under /tmp (which the jail tmpfs would
# otherwise hide) -- bind all of these so a node-based agent can run fully jailed. These are the
# agent's OWN dirs; the grader dir /opt/task_grader stays tmpfs-masked regardless.
ENV TASK_BIND_RW="/root /logs /tmp/codex-home /tmp/codex-secrets"

# Login-shell venv restore (/app/.venv first on PATH after /etc/profile resets it) is handled by
# the generic /etc/profile.d/zz-task-venv.sh that install.sh writes -- no per-task snippet needed.

ENV UV_CACHE_DIR=/tmp/uv-cache
CMD ["bash"]
