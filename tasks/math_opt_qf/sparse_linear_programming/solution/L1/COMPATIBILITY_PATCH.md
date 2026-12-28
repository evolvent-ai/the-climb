# HPR-LP v0.1.0 compatibility patch

The vendored tree is commit `1941fbcfbf2dae14e4a439b22f0ea1e1c05f4a29` from
PolyU-IOR/HPR-LP. The host-result compatibility change replaces three temporary
`CuVector` allocations in `collect_results_gpu!` with `Vector` allocations.
The published `HPRLP_results` fields are declared as host `Vector{Float64}` and
the next statements already copy the unscaled device values to the host. This
fix changes neither the iteration, restart, scaling, nor stopping algorithm.

The host scaling implementation applies each diagonal factor with Julia's
`lmul!(Diagonal(...), A)` and `rmul!(A, Diagonal(...))`. These replace the
upstream `A .= DA * A * EA` sparse matrix products, in the same left-then-right
order. The ten Ruiz steps, Pock–Chambolle step, factors and b/c normalization
remain unchanged. A development audit compares every LP and scaling-info field
against the original implementation on all 12 complete-panel LPs. All values
match exactly. On its CPU worker, fresh-case allocation volume falls from
5.2–20.9 GB to 0.4–1.8 GB, and scaling time falls from 4.3–31.8 seconds to
1.0–5.3 seconds. These are preprocessing measurements, not GPU solve times or
proof of cross-worker score stability. Full GPU checks and calibration are
separate release gates.

The upstream manifest pinned CUDA.jl 5.8.2, whose initialization guard rejects
the CUDA 13 driver exposed by the current Modal H100 fleet before HPR-LP starts.
The vendored manifest therefore pins CUDA.jl 5.11.0, the first reviewed line
used here with CUDA 13 support. This is
a runtime dependency compatibility update only; no HPR-LP numerical code or
algorithm parameter is changed by it.

The task environment also carries a Julia `LocalPreferences.toml` pin for the
CUDA runtime/compiler artifacts at `13.2`. The Modal image installs that exact
artifact and precompiles `HPRLP`, `CUDA`, and package extensions before the
offline candidate jail starts. This prevents a cold H100 worker from selecting
a different lazy artifact and spending the per-instance solve budget compiling
`AtomixCUDAExt`; it does not alter HPR-LP's numerical method.

`hpr_adapter.jl` is task-owned glue. It reads the frozen binary CSR protocol,
uses upstream's own interval-row standard-form conversion and GPU solver, then
maps its equality/lower/upper/boxed duals back to the task verifier's original
row-bound convention.

The adapter requests HPR's original-coordinate stopping tolerance at half the
external target. In paired same-worker experiments, the former factor `0.02`
made HPR solve much more tightly than the independent certificate required:
the 15-million-nonzero block case took 46.9/96.1 seconds at the `1e-6`/`1e-8`
targets, versus 22.6/62.7 seconds with factor `0.5`; all four certificates
passed. The tolerance studies also retain failed targets and measurements
with factor `1.0`. The factor `0.5` supplies a numerical margin while using
the published HPR residual equations. cuPDLPx's PSLP postsolve has a different
norm mapping; its adapter setting is validated independently.

This setting is part of the compiled system image. Updating the Julia source
requires rebuilding that image; context preparation and the final Dockerfile
check every HPR source/dependency file and the sysimage against the build receipt
before accepting the artifact.

The adapter also mirrors HPR-LP's formulation-time removal of empty or
completely free rows when reconstructing original-row duals. Eliminated rows
receive dual zero. This prevents an out-of-bounds slice on generated LPs with
structurally empty rows and does not change HPR-LP's optimization path.

The adapter gives the published solver its full per-target budget. The common
parent enforces the end-to-end monotonic deadline including process startup,
scaling, host/device transfer and output. The former `wall_cap * 0.50` policy was
removed because it shortened L1's numerical solve without measuring actual
setup overhead. A solver that has not returned a valid certificate before the
common deadline receives zero target credit.

The reference runtime uses a Julia 1.11.7 system image built with
PackageCompiler 2.4.2 and `cpu_target="generic"`. Its precompile workload is a
public 32-row, 48-column planted LP. The build retains the pinned HPR dependency
manifest and records the system-image SHA-256, wrapper sources and compiler
manifest. A writable first depot under `/tmp` holds per-process scratch state;
the pinned dependency depot remains read-only. Exact namespace measurements
must verify the resulting runtime on each release image before calibration.
