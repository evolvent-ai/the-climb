# Author reproduction

The application data manifest pins the original compressed source files, the
Netlib `emps.c` decoder, expanded MPS bytes and PGLib inputs. Prepare them in an
author directory outside the task:

```bash
python3 solution/repro/prepare_application_data.py --output /path/to/author-data
```

The script verifies every input hash before accepting it. It compiles the
pinned small format decoder, expands the historical compressed MPS format, and
stores ordinary MPS in deterministic gzip containers. HiGHS reads the expanded
continuous models; integer columns are rejected. The PGLib conversion is
implemented in `environment/tools/pglib_dc_opf.py` and retains convex cost
epigraphs and inter-period generator ramp limits.

Create a private suite with `tests/provision_private_suite.py`. A fixed private
root reproduces the generated instances and algorithm seeds; the application
panel stays fixed. Keep the root and suite out of the agent handout. The public
suite and its input files are already under `environment/data/public/`.

For full source reconstruction, prepare the image context using
`environment/prepare_context.py`, supplying
the frozen suite, `author-data/application_inputs`, and a completed,
source-bound HPR system-image study and the matching local co-resident source
through `--coresident-source`. The latter is pinned in the runtime README; the
HPR study is a GPU-built Julia runtime
artifact; its receipt binds the adapter, all Julia solver source, dependencies
and artifact hashes. `environment/runtime/task.Dockerfile` consumes the pinned runtime base.
Build and push through the repository's remote BuildKit workflow.

The current `environment/Dockerfile` is a small cleanup layer over the calibrated
task image and can use the ordinary repository image-build entrypoint. The full
CUDA/Julia source build follows the prepared-context procedure in
[`environment/runtime/README.md`](../../environment/runtime/README.md), because
it additionally needs the HPR GPU compilation artifact and private application
inputs. The deployed immutable image is pinned in `task.toml`; its original remote build and registry
readback receipts are archived at the immutable Git paths in
[`../reference.md`](../reference.md). Rebuilding from new
runtime or reference-artifact bytes requires fresh calibration and installed
acceptance before replacing that pin.

Reference calibration executes all three frozen methods on the full suite
using `pipeline.step_2_evaluate.evaluate_methods`. Each report records every
process outcome, independent KKT residual, elapsed time and materialized LP
fingerprint. `reference_evidence.py` recomputes all aggregates and binds them to
the suite, source archives, clean-built binaries, numerical runtime, grader and
physical GPU. Reference metadata keeps score.value null in rerun mode. Calibration authenticates
the source and evaluation contract after five-root ordering, same-source replay,
independent input checks and complete evaluation budgets pass. Final scoring uses
the actual same-worker reference scores.

The completed schema-8 calibration receipt is
[archived calibration.json](https://huggingface.co/datasets/Jakumetsu/the-climb-bench-eval/resolve/89d430c495811c0dc465cf3c8646455c95eb115b/archives/objects/92bdc89a8e5872ffac013fad549a3bc33133c7919754b29c39fe1d3ba01ecdd5), SHA256
`92bdc89a8e5872ffac013fad549a3bc33133c7919754b29c39fe1d3ba01ecdd5`.
It includes source archives, compiled binaries, full outcome tables, worker
identities, five-root ordering evidence and complete timing controls.
The archived installed-image evidence records three workers passing the actual
entrypoints and same-source 0.01 tolerance. The archived native Sol/max trial
retains the provider adapter and harness, model/effort response receipts,
trace, submitted source, loop-test and final reports, clean-built binaries, live
references and sandbox-cleanup observation. These historical records are
indexed in `../reference.md`; they are not required as runtime downloads.

The exact scientific study drivers are retained in `study-drivers/`.
The archived `solution/repro/study-drivers/manifest.json` maps each original file to its path and SHA256 in its measured
study plan. They are author tools executed as root outside the agent namespace.
Use a fresh sandbox from the pinned `[environment].docker_image`, with one
H100 SXM (`H100!` on Modal), exactly 32 CPUs and 65536 MiB memory. Upload the
drivers to `/opt/task-study/jobs/sparse-linear-programming/` and run a fixed-panel
same-source comparison with:

```bash
TASK_STUDY_NAME=rerun-calibration-repeat-0 \
TASK_STUDY_SANDBOX_ID="$ACTUAL_SANDBOX_ID" \
TASK_STUDY_CPUS=32 TASK_STUDY_MEMORY_MB=65536 \
/usr/bin/python3 -I \
  /opt/task-study/jobs/sparse-linear-programming/calibrate_rerun.py
```

This clean-builds the L2 candidate and the three frozen references and writes
the complete results under `/opt/task-study/`. Supply the actual sandbox identity
in the environment; do not reuse a recorded worker identity. A fresh sandbox
is necessary because the driver deliberately refuses to overwrite artifacts.
It checks source identity, the complete panel, the 0.01 replay tolerance and
live semantic ordering. The fixed panel and algorithm seeds are already in
the grader-private portion of the pinned image.

For new-root confirmation, use `tests/provision_private_suite.py` to create a
new author-private suite with the same application inputs. Place it under
`/opt/task-study/jobs/sparse-linear-programming/private/confirmation-v2/suite-0.json`
and use `TASK_STUDY_NAME=rerun-confirmation-repeat-0`. This evaluates all three
references on that new root. New-root results are new evidence; the committed
receipt records the hashes of the four roots selected before the original
confirmation runs.

For installed entrypoint reproduction, upload `solution/` as `/solution` on a
fresh instance of the same image, then run:

```bash
bash /solution/solve.sh
/opt/task_infra/bwrap_launch.sh loop-test submit
bash /opt/task_grader/test.sh
```

The loop-test receipt is root-private under `/var/lib/task/evaluations/`; final
candidate and live reference reports are under `/logs/verifier/`. Compare
case fingerprints, seeds, caps, targets, source-tree hashes and aggregate
scores. Allow at most 0.01 score difference between repetitions of identical
source on the same worker. Retain all results, including failures, and delete
the author sandbox after collecting its artifacts.
