# syntax=docker/dockerfile:1.7
FROM python:3.12-slim-bookworm AS task_data
RUN python -m pip install --no-cache-dir huggingface_hub==0.36.0
COPY download_data.py hf-data.json /build/
RUN --mount=type=secret,id=hf_token,required=true \
    --mount=type=tmpfs,target=/tmp/hf \
    python /build/download_data.py --output /out \
        --token-file /run/secrets/hf_token --cache-dir /tmp/hf

FROM python:3.12-slim-bookworm AS task_sources
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY build/ /build/
COPY upstream/ /upstream/
RUN python /build/materialize_upstream.py --source-root /upstream --output /sources/vendor

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git bubblewrap cmake g++ ninja-build python3 python3-pip \
    util-linux xz-utils && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir \
    highspy==1.11.0 numpy==2.2.6 scipy==1.15.3 PyYAML==6.0.2 pytest==8.4.2

RUN curl --fail --location --retry 3 \
      https://julialang-s3.julialang.org/bin/linux/x64/1.11/julia-1.11.7-linux-x86_64.tar.gz \
      -o /tmp/julia.tar.gz \
    && echo 'aa5924114ecb89fd341e59aa898cd1882b3cb622ca4972582c1518eff5f68c05  /tmp/julia.tar.gz' | sha256sum -c - \
    && tar -xzf /tmp/julia.tar.gz -C /usr/local \
    && ln -s /usr/local/julia-1.11.7/bin/julia /usr/local/bin/julia \
    && rm /tmp/julia.tar.gz

COPY _task/reference/L1/ /opt/task-reference/L1/
ENV JULIA_DEPOT_PATH=/opt/task-reference/depot \
    JULIA_NUM_THREADS=8 JULIA_NUM_PRECOMPILE_TASKS=8 JULIA_CPU_TARGET=generic
RUN julia --startup-file=no --project=/opt/task-reference/L1/hpr_lp \
    -e 'using Pkg; Pkg.instantiate(;verbose=true); Pkg.precompile(); using HPRLP, CUDA'

COPY --from=task_sources /sources/vendor/zlib /opt/zlib-source
RUN cmake -G Ninja -S /opt/zlib-source -B /opt/zlib-build \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/task-build-inputs/task-zlib \
      -DZLIB_BUILD_EXAMPLES=OFF \
    && ninja -j 8 -C /opt/zlib-build install \
    && rm -rf /opt/zlib-build /opt/zlib-source
COPY --from=task_sources /sources/vendor/ /opt/task-build-inputs/cupdlpx-base/
COPY source/ /app/source/
COPY tools/ /opt/task-tools/
COPY _task/grader/scientific_domains.json /opt/task-tools/scientific_domains.json
COPY data/ /opt/task-data/
COPY --from=task_data /out/environment/data/public/ /opt/task-data/public/
COPY task_candidate_adapter.c build_candidate.py /opt/task-build-inputs/
COPY build_candidate.py /usr/local/bin/task_build_candidate
RUN chmod 0555 /usr/local/bin/task_build_candidate \
    && python3 -I -c 'import sys; sys.path.insert(0, "/opt/task-build-inputs"); from pathlib import Path; from build_candidate import EXACT_EDITABLE; [Path("/opt/task-build-inputs/cupdlpx-base", r).unlink(missing_ok=True) for r in EXACT_EDITABLE]' \
    && mkdir -p /opt/task-runtime/artifact /opt/task-runtime/venv \
    && python3 /usr/local/bin/task_build_candidate \
    && chmod -R a-w /opt/task-build-inputs /opt/task-runtime /opt/task-tools

COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
ENV PYTHONPATH=/opt/task-tools TASK_INFRA_DIR=/opt/task_infra \
    OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
WORKDIR /app
CMD ["sleep", "infinity"]
