# syntax=docker/dockerfile:1
# Development image recipe. Runtime/ladder assets remain absent until QC passes.
FROM openroad/orfs@sha256:2894c8431c5b0c778ba39a25dbbf1621ad52546098c43eb211a7f1deb039af66

USER root
ENTRYPOINT []
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    QT_QPA_PLATFORM=offscreen \
    UV_LINK_MODE=copy \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates build-essential autoconf flex bison help2man \
    libfl-dev numactl python3-venv python3-yaml xz-utils libelf-dev time \
    z3=4.8.12-1 \
    && rm -rf /var/lib/apt/lists/*

COPY build/ /opt/task_noc/public/build/
COPY physical/ /opt/task_noc/public/physical/
COPY simulation/ /opt/task_noc/public/simulation/
COPY vendor/ /opt/task_noc/public/vendor/
COPY source_lock.json feedback.py /opt/task_noc/public/
RUN python3 /opt/task_noc/public/build/postroute_scripts.py --install
RUN python3 /opt/task_noc/public/build/bootstrap.py sources --root /work
RUN python3 /opt/task_noc/public/build/bootstrap.py software-tools --root /work
RUN python3 /opt/task_noc/public/build/bootstrap.py verilator --root /work
RUN python3 /opt/task_noc/public/build/bootstrap.py generate --root /work
# Upstream attaches generated HAL headers to the final ELF, so object files
# can race their generation. Complete the author's header rules before -j8.
RUN PATH="/work/src/gwaihir/.venv/bin:/work/tools:$PATH" \
    BENDER_GIT_SUBMODULES=false BENDER_LOCAL=true \
    SN_LLVM_BINROOT=/opt/task-noc-snitch-llvm/bin \
    make -C /work/src/gwaihir -j1 \
      GW_ROOT=/work/src/gwaihir BENDER=/work/tools/bender \
      '_GW_NO_DEPS_GOALS=%' CHS_SW_LTOPLUG= \
      /work/src/gwaihir/.generated/gw_addrmap.h \
      /work/src/gwaihir/.generated/gw_raw_addrmap.h \
      /work/src/gwaihir/sw/snitch/runtime/impl/snitch_cluster_cfg.h \
      /work/src/gwaihir/sw/snitch/runtime/impl/snitch_cluster_addrmap.h \
      /work/src/gwaihir/sw/snitch/runtime/impl/snitch_cluster_raw_addrmap.h \
      /work/src/gwaihir/sw/snitch/runtime/impl/snitch_cluster_peripheral.h \
      /work/src/gwaihir/sw/snitch/runtime/impl/snitch_cluster_peripheral_addrmap.h
# Release builds install the exact qualified RISC-V programs. The build argument
# separates the two BuildKit cache entries because secret contents are not keyed.
ARG MICRO_SOFTWARE_MODE=source
RUN --mount=type=secret,id=micro_qualified_software,target=/tmp/qualified-software.tar.gz \
    set -eu; \
    case "$MICRO_SOFTWARE_MODE" in \
      qualified) \
        echo '62f802da89ad29827ddc083e4d77f5eca5dd8798edd371f0c269f7f6c3259396  /tmp/qualified-software.tar.gz' | sha256sum -c -; \
        tar -xzf /tmp/qualified-software.tar.gz -C / ;; \
      source) \
        test ! -e /tmp/qualified-software.tar.gz; \
        python3 /opt/task_noc/public/build/build_software.py ;; \
      *) exit 2 ;; \
    esac

# The upstream compiler archives and generated Python packages remain at their
# installed absolute paths. The agent receives these inputs read-only.
RUN chmod -R a+rX /opt/task_noc /opt/task-noc-python /opt/task-noc-gcc \
    /opt/task-noc-snitch-llvm /work \
    && mkdir -p /models /var/lib/task-noc/evaluations

COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
COPY _task/grader/ /opt/task_grader/noc/tests/
RUN cp -a /opt/task_noc/public /opt/task_grader/noc/environment \
    && rm /opt/task_noc/public/build/bootstrap.py /opt/task_noc/public/build/build_software.py \
          /opt/task_noc/public/build/install_workspace.py /opt/task_noc/public/build/postroute_scripts.py \
    && chown -R root:root /opt/task_grader \
    && chmod 700 /opt/task_grader \
    && cp /opt/task_infra/loop_test.py /opt/task_noc/public/infra_loop_test.py \
    && chmod 755 /opt/task_noc/public/feedback.py \
    && ln -sf /opt/task_noc/public/feedback.py /usr/local/bin/loop-test

ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=7200
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV PATH=/work/tools/verilator/bin:/work/tools:/opt/task-noc-gcc/bin:/opt/task-noc-snitch-llvm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_APP_DIR=/app \
    TASK_TESTS_DIR=/opt/task_grader \
    TASK_BIND_RO="/work /OpenROAD-flow-scripts" \
    TASK_ORACLE_CMD="/usr/bin/python3 -I /opt/task_grader/noc/tests/loop_test_cli.py" \
    TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC} \
    TASK_SNAPSHOT_PATHS="hw"

WORKDIR /app
CMD ["bash"]

# Deployment-owned initialization runs before agent setup.
COPY _delivery/initialize.py /opt/task_noc/delivery/
COPY _delivery/research_budget.py /opt/task_grader/noc/tests/research_budget.py
COPY task_runtime/session.py /opt/task_grader/noc/task_runtime/session.py
RUN apt-get update \
    && apt-get install -y --no-upgrade --no-install-recommends tmux=3.2a-4ubuntu0.2 \
    && rm -rf /var/lib/apt/lists/* \
    && chown root:root /opt/task_grader/noc/tests/research_budget.py /opt/task_grader/noc/task_runtime/session.py \
    && chmod 400 /opt/task_grader/noc/tests/research_budget.py /opt/task_grader/noc/task_runtime/session.py \
    && ln -s /opt/task_grader/noc/tests/research_budget.py /opt/task_grader/research_budget.py \
    && ln -s /opt/task_grader/noc/task_runtime/session.py /opt/task_grader/research_session.py \
    && echo 'c37d6b9bf5d424c744275b82a0606383615e9120e735c778373cc9e7b0483e42  /opt/task_grader/noc/tests/research_budget.py' | sha256sum -c - \
    && echo '6684c9b0bd4af08461f9e476e0abee9c3f08daa5d55ed6fb7c663c000e09f83d  /usr/bin/tmux' | sha256sum -c -

# Original QC PDN override; preserve the recipe's absolute path and exact bytes.
COPY _delivery/pdn.tcl /work/pdn_cut_pitch_r01/pdn.tcl
RUN echo 'fd571f2a131207f2d1e592e535d1536ce8e758e66fd511023f2d13f0a5f25100  /work/pdn_cut_pitch_r01/pdn.tcl' | sha256sum -c - \
    && chown root:root /work/pdn_cut_pitch_r01 /work/pdn_cut_pitch_r01/pdn.tcl \
    && chmod 755 /work/pdn_cut_pitch_r01 \
    && chmod 444 /work/pdn_cut_pitch_r01/pdn.tcl

RUN chmod 444 /opt/task_grader/noc/tests/assets/evaluator.json /opt/task_grader/noc/tests/assets/calibration.json \
    && if [ ! -e /usr/local/bin/python ]; then ln -s /usr/bin/python3 /usr/local/bin/python; fi
