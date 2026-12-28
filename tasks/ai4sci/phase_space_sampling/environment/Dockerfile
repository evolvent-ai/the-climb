# cnf_phase_space - single container: agent, co-resident loop-test backend, and the
# shared-mode final verifier all live here.
#
# Layout (all baked, nothing fetched at scoring time):
#   /opt/task/pepper   Pepper 1.13.1 (GPLv3) + FORM + LHAPDF 6.5.6 + NNPDF30_nlo_as_0118 + process data 2.1.0
#   /opt/task/venv     protected scorer/control-plane venv from pyproject.toml/uv.lock
#   /app/.venv         independent, writable candidate venv from the same lock
#   /app             the agent's editable tree
#   /opt/task_grader   grader tree (root, 0700) - masked from the agent by the harness jail
#
# The grader runs candidate code through /opt/task_infra/candidate_exec.py. Both
# phases expose /app/.venv read-only; training additionally binds /opt/task/pepper.
# Sampling has an otherwise EMPTY /opt, so it cannot evaluate matrix
# elements. That is what keeps "unweighting efficiency" honest: a sampler that
# could call the matrix element while proposing could pre-unweight and report
# flat weights. See solution/reference.md, attack surfaces.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git curl ca-certificates pkg-config \
        autoconf automake libtool m4 zlib1g-dev bzip2 xz-utils \
        python3 python3-dev python3-pip python3-venv \
        libopenmpi-dev openmpi-bin libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

# Grader-side python deps on the SYSTEM interpreter: verify.py / loop_test_cli.py read
# YAML and numpy arrays under /usr/bin/python3 (shared-mode verifier). pybind11 is
# the build dependency of Pepper's python bindings. Noble has the PEP 668 marker.
RUN python3 -m pip install --no-cache-dir --break-system-packages \
        pyyaml==6.0.2 numpy==2.2.6 pybind11==2.13.6

ENV TASK_PEPPER_PREFIX=/opt/task/pepper

# --- FORM (symbolic manipulation; Pepper shells out to it for colour algebra) -----
# Pinned to the commit the pilot built. --disable-float avoids the GMP/MPFR deps.
ARG FORM_COMMIT=c9e09c334c8710e30dd0aa68277f6cedf25ec96f
RUN git clone https://github.com/vermaseren/form.git /tmp/form \
    && cd /tmp/form && git checkout ${FORM_COMMIT} \
    && autoreconf -i \
    && ./configure --prefix=${TASK_PEPPER_PREFIX} --disable-float \
    && make -j"$(nproc)" && make install \
    && rm -rf /tmp/form \
    && ${TASK_PEPPER_PREFIX}/bin/form -v 2>&1 | head -1 || true

# --- LHAPDF 6.5.6 + the PDF set Pepper defaults to --------------------------------
ARG LHAPDF_COMMIT=6292254c1dccea242ea0aafba81a6b096087a197
RUN git clone https://gitlab.com/hepcedar/lhapdf.git /tmp/lhapdf \
    && cd /tmp/lhapdf && git checkout ${LHAPDF_COMMIT} \
    && autoreconf -i \
    && ./configure --prefix=${TASK_PEPPER_PREFIX} --disable-python \
    && make -j"$(nproc)" && make install \
    && rm -rf /tmp/lhapdf
ARG PDFSET=NNPDF30_nlo_as_0118
ARG PDFSET_SHA256=35b7ac669a08d9575a3bfffd155145c86b49f9d72eabb8333c2dc111c5c2a12c
RUN curl -fsSL -o /tmp/pdf.tar.gz "https://lhapdfsets.web.cern.ch/lhapdfsets/current/${PDFSET}.tar.gz" \
    && echo "${PDFSET_SHA256}  /tmp/pdf.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/pdf.tar.gz -C ${TASK_PEPPER_PREFIX}/share/LHAPDF \
    && rm -f /tmp/pdf.tar.gz \
    && test -f ${TASK_PEPPER_PREFIX}/share/LHAPDF/${PDFSET}/${PDFSET}.info

# --- Pepper 1.13.1 (gitlab.com/spice-mc/pepper, GPLv3) with Kokkos/CUDA, MPI, -----
# --- LHAPDF, HDF5 and the pyper Python bindings; process data 2.1.0 from Zenodo ---
# Kokkos_ARCH_HOPPER90 = sm_90 (H100 / H200 class). The process-data tarball is
# fetched by IPv4 with its MD5 pinned (the same hash Pepper's own
# CMake/FetchProcessData.cmake declares) and handed to FetchContent by directory,
# so the build never depends on Zenodo being reachable from CMake itself.
ARG PEPPER_COMMIT=c81cd0c55aab016a303dffbace8daf54598079dd
ARG PEPPER_DATA_URL="https://zenodo.org/records/21956675/files/pepper_data.tar.gz?download=1"
ARG PEPPER_DATA_MD5=161b2b2a2b0fe66fb1a48877e8d70815
RUN git clone https://gitlab.com/spice-mc/pepper.git /tmp/pepper \
    && cd /tmp/pepper && git checkout ${PEPPER_COMMIT} \
    && curl -4 -fsSL -o /tmp/pepper_data.tar.gz "${PEPPER_DATA_URL}" \
    && echo "${PEPPER_DATA_MD5}  /tmp/pepper_data.tar.gz" | md5sum -c - \
    && mkdir -p /tmp/pd && tar -xzf /tmp/pepper_data.tar.gz -C /tmp/pd \
    && d="$(dirname "$(find /tmp/pd -name '2j.csv' | head -1)")" \
    && mkdir -p external && mv "$d" external/process_data-2.1.0 && rm -rf /tmp/pd /tmp/pepper_data.tar.gz \
    && cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=${TASK_PEPPER_PREFIX} \
        -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_HOPPER90=ON -DKokkos_ENABLE_SERIAL=ON \
        -DPEPPER_DATA_FETCHING_ENABLED=ON \
        -DFETCHCONTENT_SOURCE_DIR_PROCESS_DATA=/tmp/pepper/external/process_data-2.1.0 \
        -DLHAPDF_ROOT=${TASK_PEPPER_PREFIX} \
        -DPEPPER_HepMC3_DISABLED=ON \
        -DPEPPER_DOCUMENTATION_DISABLED=ON \
        -DPEPPER_ENABLE_INTEGRATION=OFF \
        -Dpybind11_DIR="$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())')" \
    && cmake --build build --parallel "$(nproc)" \
    && cmake --install build \
    && rm -rf /tmp/pepper \
    && test -f ${TASK_PEPPER_PREFIX}/bin/pepper \
    && test -d ${TASK_PEPPER_PREFIX}/lib/python3/dist-packages/pyper \
    && d="$(dirname "$(find ${TASK_PEPPER_PREFIX}/share -name '2j.csv' | head -1)")" \
    && test -n "$d" && ln -sfn "$d" ${TASK_PEPPER_PREFIX}/share/process_data \
    && test -f ${TASK_PEPPER_PREFIX}/share/process_data/6j.csv

# Runtime environment for Pepper. PEPPER_DATA_PATH is compiled in for THIS prefix
# but is set explicitly anyway (Pepper honours the override, src/settings.cpp).
# Pepper is MPI-enabled and calls MPI_Init even as a single process; Open MPI's
# singleton start-up spawns an `orted` that hangs on this container's networking.
# OMPI_MCA_ess_singleton_isolated=1 runs singletons without it (measured: session
# init 36 s instead of a hang). lib/ps/pepper_bridge.py sets the same defaults.
ENV PEPPER_DATA_PATH=${TASK_PEPPER_PREFIX}/share/process_data \
    LHAPDF_DATA_PATH=${TASK_PEPPER_PREFIX}/share/LHAPDF \
    LD_LIBRARY_PATH=${TASK_PEPPER_PREFIX}/lib \
    PYTHONPATH=${TASK_PEPPER_PREFIX}/lib/python3/dist-packages \
    OMPI_MCA_ess_singleton_isolated=1 \
    OMPI_MCA_btl_vader_single_copy_mechanism=none \
    OMP_NUM_THREADS=8

# --- protected and candidate environments -----------------------------------
# Resolve the same frozen stack twice, using independent package inodes. Only
# /app/.venv is participant-writable; scoring never syncs it. The trusted venv
# must never import from it, including through Python startup hooks.
# The system CPython 3.12 ABI is required by Pepper's pybind11 extension.
ENV UV_PROJECT_ENVIRONMENT=/app/.venv \
    TASK_PREBUILT_VENV=/app/.venv \
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/tmp/uv-cache
RUN python3 -m pip install --no-cache-dir --break-system-packages uv==0.9.20

WORKDIR /app
COPY pyproject.toml /app/pyproject.toml
COPY uv.lock /app/uv.lock
RUN UV_PROJECT_ENVIRONMENT=/opt/task/venv uv sync --frozen --python /usr/bin/python3 --project /app \
    && uv sync --frozen --python /usr/bin/python3 --project /app \
    && printf '%s\n' "${TASK_PEPPER_PREFIX}/lib/python3/dist-packages" \
        > /opt/task/venv/lib/python3.12/site-packages/task_pepper.pth \
    && chmod -R o+rX /opt/task/venv /app/.venv \
    && rm -rf /tmp/uv-cache

# --- the agent's editable tree ----------------------------------------------
COPY interface.py /app/interface.py
COPY score_local.py /app/score_local.py
COPY config.yaml /app/config.yaml
COPY sampler.py /app/sampler.py
COPY lib/ /app/lib/

# Build-time sanity: the fixed interface can be imported for its constants
# without executing any submitted code, and the starter exposes both entrypoints.
RUN /opt/task/venv/bin/python - <<'PY'
import ast, sys
tree = ast.parse(open("/app/sampler.py").read())
names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
for fn in ("train", "load"):
    if fn not in names:
        sys.exit(f"/app/sampler.py must define {fn}()")
import importlib.util
spec = importlib.util.spec_from_file_location("_iface", "/app/interface.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
assert mod.TRAIN_ENTRY == ("sampler", "train") and mod.LOAD_ENTRY == ("sampler", "load")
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

ENV TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_ORACLE_CMD="/opt/task/venv/bin/python -I /opt/task_grader/loop_test_cli.py" \
    HANDOUT_DIR=/opt/task_grader/_handout

# Submit-time source snapshots: the verifier retrains from source, so only code
# and config need snapshotting - never checkpoints or samples.
ENV TASK_SNAPSHOT_PATHS="*.py lib/*.py lib/ps/*.py config.yaml pyproject.toml uv.lock"

# Injected by `climb build-image` from task.toml; the ARG defaults only
# cover a manual docker build.
ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=4800
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

# Keep env-based root helpers on the protected interpreter, including login
# shells. Documented candidate commands use /app/.venv/bin/python explicitly;
# uv add selects /app/.venv through UV_PROJECT_ENVIRONMENT above.
ENV PATH="/opt/task/venv/bin:${TASK_PEPPER_PREFIX}/bin:${PATH}" \
    VIRTUAL_ENV=/opt/task/venv

CMD ["bash"]
