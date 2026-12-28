# Reproducing the cuPDLPx and HPR runtime

The task uses a CUDA C runtime and a GPU-precompiled Julia reference runtime.
The source recipes rebuild the current neutral installation. `runtime/Dockerfile`
builds the CUDA/Julia base. `runtime/task.Dockerfile` consumes the resulting
immutable base through the required `TASK_RUNTIME_IMAGE` build argument and a
new source-bound HPR system image. The canonical task image pin is updated only
after the actual image is built and qualified; an older image's recorded scores
do not qualify the changed installation.

Both source recipes use the same pinned HF input release. Small source notices,
the public suite definition and the source manifest remain in Git.

`environment/prepare_context.py` prepares a full-source context outside the task tree.
Run it with `--runtime-only --output <base-context>` for the base image. For
the task image, use `--suite <frozen-suite.json> --sysimage-study <completed-study>`
with `--application-inputs <author-data/application_inputs>` and
`--output <task-context>`. The system-image study directory contains
`result.json`, `execution.json` and the collected `artifacts/`. The command
checks the adapter, compressed artifact and decompressed system-image hashes
before staging the full source recipe as `Dockerfile` and its inputs:

- `_task/coresident/`: the frozen current shared runtime and canonical metadata reader,
  separately recorded in `_task/current-source.json`.
- `_task/reference/L1/`: the complete `solution/L1/` source, dependency manifests
  and documented compatibility patch.
- `_task/grader/`: the frozen `tests/` implementation and `_handout/` copies of
  the fixed C adapter and build script. Its private `evaluation_suite_v3.json`
  supplies the identical complete panel for loop-test and final evaluation.
- `_task/reference-system-image/`: the verified output of the Julia build below,
  including the decompressed `hpr_sysimage.so`, TaskReference package, executable
  wrapper and `result.json` build receipt.

The preparer accepts frozen current `infra/coresident` sources and stages the
canonical metadata reader. `_task/current-source.json` records their exact
build-input hashes. `tests/ladder/evidence_manifest.json` selects the original
calibration bytes from the repository archive and installs them at their recorded
grader-relative locations. These records remain historical evidence. A fresh
qualification must bind the current protocol, actual runtime and new system image
before this installation is eligible for release.

The four original BLAKE2 personalization domains are pinned in archived
`scientific_domains.json` and copied into the public and protected tool
installations. The Python, C and Julia binary adapters use the same versioned neutral wire
header. Seeds, LP coefficients, accuracy targets, resource limits and scoring
formulas are unchanged; the rebuilt transport and system image require fresh
qualification.

Construct images with a remote builder, using `--platform linux/amd64`,
`--provenance=false` and `--push`. Read the manifest digest back from the
registry before using an image. Preserve the exact context file hashes,
BuildKit metadata, registry manifest and build log. The base recipe pins
CUDA 12.4.1, Julia 1.11.7 and the Python numerical packages. It compiles
cuPDLPx for `sm_90` with the fixed offline PSLP/zlib dependencies.

The HPR source is MIT-licensed v0.1.0 with the compatibility changes documented
in `solution/L1/COMPATIBILITY_PATCH.md`. Its Julia manifest and local CUDA
preferences are checked in. HPR's CUDA.jl runtime and the C solver's CUDA toolkit
are distinct pinned dependencies; their results are calibrated in the same
immutable image and on the same declared H100 hardware contract.

Run `solution/L1/sysimage/build.py` in an H100 sandbox created from the base
runtime, with the reference accessible as `/opt/task-reference`. Preserve that
mount spelling: TaskReference's manifest and compiled method paths depend on it.
The script installs PackageCompiler 2.4.2 from the checked-in manifest, compiles
with `cpu_target="generic"`, and exercises only a fixed public 32-by-48 LP.
It then checks two independent certificates through the production offline
candidate namespace. No calibration or hidden case is used for compilation.
The output includes the compressed system image and source/manifest hashes.
Verify both the compressed hash and decompressed image hash during collection.
Request `H100!` on Modal and verify the actual device is NVIDIA H100 80GB HBM3.
The exclamation mark prevents automatic substitution of an H200. Scientific
workers use 32 CPU and 64 GiB; independent CPU certificate audits use 16 CPU
and no GPU.

The full source recipe checks the image and adapter hashes against that receipt.
It places the reference under `/opt/task_grader/reference_runtime`, with the
stable `/opt/task-reference` symlink pointing into the masked grader tree.
The live agent and candidate namespace must both fail to read the reference;
the trusted reference evaluator mounts it explicitly. Every release must
validate these boundaries on the actual published image.

The final layer also records installed compiler, CUDA, Julia, Python and
reference-runtime file hashes in `/opt/task-runtime/runtime_manifest.json`.
Calibration worker receipts bind that manifest to their reports. Final scoring
checks the same manifest, application-data bytes, grader and namespace code,
source archives, compiled reference artifacts and complete per-target records.
The serial rerun mode calibrates and replays the three semantic references on
three independent workers. For final scoring, each LP at the formal 1e-6 target
forms a serial block: candidate, L1, L2, L3, then the next LP. All methods share
the same frozen LP bytes, keyed algorithm seed, 60-second parent deadline and
original-coordinate KKT checks. The three live reference metrics and exact
zero-certificate floor determine the reward. loop-test uses the same complete
evaluation path for the candidate alone. Per-method active time and complete
serial command time are recorded separately; the complete candidate and
three-reference verifier must fit within 7,200 seconds.

The source recipe can reproduce the environment, but new compiler, dependency
or system-image bytes require fresh calibration. A previously measured score
is not inherited merely because the method's upstream version is unchanged.
