# syntax=docker/dockerfile:1.7
ARG TASK_RUNTIME_IMAGE
FROM python:3.12-slim-bookworm AS task_data
RUN python -m pip install --no-cache-dir huggingface_hub==0.36.0
COPY download_data.py hf-data.json /build/
RUN --mount=type=secret,id=hf_token,required=true \
    --mount=type=tmpfs,target=/tmp/hf \
    python /build/download_data.py --output /out \
        --token-file /run/secrets/hf_token --cache-dir /tmp/hf

# Build the base with runtime/Dockerfile and the documented frozen context.
# The final layer consumes a GPU-precompiled, source-bound Julia artifact.
FROM ${TASK_RUNTIME_IMAGE}

COPY _task/reference/L1/hpr_adapter.jl /opt/task-reference/L1/hpr_adapter.jl
COPY _task/reference/L1/hpr_lp/ /opt/task-reference/L1/hpr_lp/
COPY _task/reference-system-image/TaskReference/ /opt/task-reference/TaskReference/
COPY _task/reference-system-image/hpr_sysimage.so /opt/task-reference/hpr_sysimage.so
COPY _task/reference-system-image/hpr_candidate /opt/task-reference/hpr_candidate
COPY _task/reference-system-image/result.json /opt/task-reference/system-image-provenance.json
RUN python3 -c 'import hashlib,json,pathlib; p=pathlib.Path("/opt/task-reference"); r=json.loads((p/"system-image-provenance.json").read_text()); assert r["complete"] is True; assert hashlib.sha256((p/"hpr_sysimage.so").read_bytes()).hexdigest()==r["system_image_sha256"]; assert hashlib.sha256((p/"L1/hpr_adapter.jl").read_bytes()).hexdigest()==r["adapter_sha256"]; assert r["reference_source_files"]; assert all(hashlib.sha256((p/"L1"/name).read_bytes()).hexdigest()==digest for name,digest in r["reference_source_files"].items())' \
    && mkdir -p /opt/task_grader \
    && mv /opt/task-reference /opt/task_grader/reference_runtime \
    && ln -s /opt/task_grader/reference_runtime /opt/task-reference \
    && chmod 0555 /opt/task-reference/hpr_candidate \
    && chmod -R a+rX /opt/task_grader/reference_runtime

COPY tools/ /opt/task-tools/
COPY _task/grader/scientific_domains.json /opt/task-tools/scientific_domains.json
COPY tools/ /app/tools/
COPY _task/grader/scientific_domains.json /app/tools/scientific_domains.json
COPY source/ /app/source/
COPY task_candidate_adapter.c build_candidate.py /opt/task-build-inputs/
COPY task_candidate_adapter.c build_candidate.py evaluate.py interface.py config.yaml /app/
COPY examples/ /app/examples/
COPY data/public/ /app/data/public/
COPY --from=task_data /out/environment/data/public/ /app/data/public/
COPY --from=task_data /out/environment/data/public/ /opt/task-data/public/
COPY build_candidate.py /usr/local/bin/task_build_candidate
COPY _task/coresident/ /opt/task_infra/
RUN /opt/task_infra/install.sh
COPY _task/grader/ /opt/task_grader/
COPY healthcheck.sh /usr/local/bin/task_healthcheck.sh
RUN test -f /opt/task_grader/private/evaluation_suite_v3.json \
    && (test -f /opt/task_grader/private/development_feedback_suite_v3.json || PYTHONPATH=/opt/task-tools:/opt/task_grader /usr/bin/python3 /opt/task_grader/provision_private_suite.py --derive-from-suite /opt/task_grader/private/evaluation_suite_v3.json --split development_feedback --data-dir /opt/task-data/public --output /opt/task_grader/private/development_feedback_suite_v3.json --verify-inputs) \
    && test -f /opt/task_grader/private/development_feedback_suite_v3.json \
    && mkdir -p /var/lib/task/evaluations \
    && chmod 0700 /var/lib/task/evaluations \
    && rm -f /usr/local/bin/task_dev \
    && rm -rf /opt/task-data/pglib_v23_07 /opt/task-data/public_suite_v1.json \
    && rm -rf /opt/task_grader/ladder/measurements \
    && find /opt/task_grader -maxdepth 1 -type f -name 'test_*.py' -delete \
    && chmod 0555 /usr/local/bin/task_build_candidate /usr/local/bin/task_healthcheck.sh \
    && /usr/local/bin/task_build_candidate \
    && /usr/bin/python3 -I /opt/task_grader/runtime_evidence.py \
    && chown -R root:root /opt/task_grader /opt/task-data /opt/task-tools /opt/task-build-inputs /opt/task-runtime \
    && chmod 0700 /opt/task_grader/private \
    && chmod 0600 /opt/task_grader/private/evaluation_suite_v3.json /opt/task_grader/private/development_feedback_suite_v3.json \
    && chmod -R a-w /opt/task_grader /opt/task-data /opt/task-tools /opt/task-build-inputs /opt/task-runtime

ARG TASK_MAX_TESTS=10
ARG TASK_ORACLE_TIMEOUT_SEC=7200
ARG TASK_AGENT_TIMEOUT_SEC=43200
ENV PYTHONPATH=/opt/task-tools:/opt/task_grader \
    TASK_SERVER=/usr/local/bin/loop_test_server.py \
    TASK_SOCK=/run/task/loop-test.sock \
    TASK_ORACLE_CMD="/usr/bin/python3 -I /opt/task_grader/loop_test_cli.py" \
    HANDOUT_DIR=/opt/task_grader/_handout \
    TASK_INFRA_DIR=/opt/task_infra \
    TESTS_DIR=/opt/task_grader \
    APP_DIR=/app \
    TASK_MAX_TESTS=${TASK_MAX_TESTS} \
    TASK_ORACLE_TIMEOUT_SEC=${TASK_ORACLE_TIMEOUT_SEC} \
    TASK_AGENT_TIMEOUT_SEC=${TASK_AGENT_TIMEOUT_SEC}

WORKDIR /app
CMD ["sleep", "infinity"]
