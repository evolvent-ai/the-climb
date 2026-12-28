# Chip Design Microarchitecture Optimization

Optimize the FlooNoC router RTL in `/app`, preserving external transaction
semantics. Buffering, arbitration, flow control, pipelines and sharing of wide
read/write channels may change.

Submit the `hw/*.sv` files named by `EDITABLE_MODULES` in
`/opt/task_noc/public/build/submission.py`, the four parameters `InFifoDepth`,
`OutFifoDepth`, `WideRwDecouple` and `VcImpl` in
`hw/synth/floo_synth_params_pkg.sv`, and optional `.svh` helpers under
`hw/include/floo_noc/user/`. Read `submission.py`, `implementation_config.py`
and `rtl_language.py` in that public build directory for the exact source,
parameter, declaration and language contract, including helper namespaces.
Preserve `floo_nw_router`'s parameter/port declarations.

`WideRwDecouple=None` with `VcImpl=VcCredit` is unsupported because the fixed
scalar links have no credit fields. `None` with `VcPreemptValid` or `VcNaive`
is allowed.

The 128-bit payload, original 512-bit endpoints, protocol types, routing/topology,
clock/reset, dependencies, software and physical recipes are fixed. Scoring
captures source once, restores other files and shares one generated network
package between system and physical evaluation.

All six original Gwaihir 4×4 TREE broadcasts (1, 2, 4, 8, 16, 32 KiB) must pass
result, trace and ROI checks. Physical evaluation covers two matching
`cluster_tile.i_router` instances and their interconnect, excluding SRAM/chimney.
Valid points require complete routing/extraction, final netlist/GDS checks,
zero native DRC errors and unrouted nets, legal placement and ownership,
nonnegative extracted setup/hold slack including constrained IO, at least one
same-clock register-setup path, and no latches. All 46 categories in
`/opt/task_noc/public/physical/route_geometry.py` must pass; these are routing
geometry checks, not manufacturing signoff.

The fixed profile is:

| Stage | Settings |
|---|---|
| System | 128-bit payload; `O3`; one simulation thread; eight jobs; six parallel broadcasts |
| Physical | ASAP7; clocks 10000/7500/5000/3500/2500 ps; two 180×310 µm regions, 750 µm gap; directional pins; maximum signal layer M7; 115-ps hold-repair margin; `lef-route-geometry`; PDN `/work/pdn_cut_pitch_r01/pdn.tcl` |
| Limits | System 6900 s, build 1500 s, simulation 6200 s, postprocessing 600 s; physical point 7100 s, flow 7000 s, link certification 120 s; inner evaluation cap 7080 s (leaving 120 s cleanup/drain headroom inside the 7200 s verifier wall). Every substep is bounded by remaining evaluation time. |

Maximize `HV(P;r)/HV(P0;r)` for valid normalized points
`(A/A0, (D/D0)*G, R/R0)`, with reference `r=(1.5,1.5,1.5)` and all
costs minimized. `A` is routed standard-cell area including adapters;
`D` is worst extracted same-clock register-setup period; `(D/D0)*G` is
cycle-weighted extracted register delay weighted by `G`, the geometric
mean of `candidate_cycles[s]["total_cycles"] / baseline_cycles[s]["total_cycles"]`
across all six completed broadcast sizes; `R` is independent active inter-router
signal bits in both directions, excluding clock/reset/power. Normalizers `A0`,
`D0`, and `R0` come from the third-clock (`5000 ps`) starter point;
`P0` is the starter's complete valid point set with `G=1`. HV is the
union-of-boxes volume to `r`; points outside contribute zero. The starter scores
1. A system failure or empty `P` scores 0 with null cost ranges. Raw extracted
register-setup period `D` (`raw_delay_ps_min`/`raw_delay_ps_max`) and
`cycle_ratio_geomean` (`G`) are reported alongside normalized cost ranges.

All work shares 48 CPUs and 256 GiB RAM, with no GPU. Evaluation overlaps one
8-CPU/16-GiB system group and five 8-CPU/40-GiB physical groups. Keep `/app/hw`
stable while feedback captures it near request start; status does not acknowledge
capture completion. Prepare subsequent candidates in separate working copies
and pause other heavy jobs during evaluation.

For local experiments, use the public commands' `--help`: capture once with
`build/submission.py`, generate a shared 128-bit candidate package with
`build/network_context.py`, then pass that snapshot/context to
`build/prepare_simulation.py --build` or `build/prepare_physical.py`, with fresh
output directories under writable storage (`/work` is read-only; pass
`--output /tmp/noc/<run>`). Standalone defaults differ; set the profile above
explicitly.
Run `simulation/run_system_tests.py` with the built `obj_dir/Vtb_gwaihir_top`,
`--execution-mode native` and `--python-runtime /work/src/gwaihir/.venv`.
For physical execution, use `ulimit -s 65536`, source
`/OpenROAD-flow-scripts/env.sh`, and run `make -C /OpenROAD-flow-scripts/flow
DESIGN_CONFIG=<physical-output>/config.mk finish drc`. Formal evaluation rebuilds
and audits the captured source.

## Feedback

`loop-test submit` evaluates current RTL and
returns score, validity, failure class, valid-point count, `cycle_ratio_geomean`,
normalized cost ranges, raw register-period delay ranges, wall time and peak
memory; the schema is in `/opt/task_noc/public/feedback.py`. You have 10 serial
calls, each capped at 7080 seconds inner wall (including 60 seconds for cleanup,
leaving 120 seconds headroom inside the 7200-second outer wall). Launched
failures and cancellations count; feedback consumes research time. See
`loop-test --help` for controls. Final evaluation uses the same protocol within
a 7,200-second (2-hour) total wall, including setup, all checks and cleanup.
Substep limits do not extend that total, and this run does not consume a
feedback call.

`loop-test` reports caught evaluation failures as `ok:false`
with `evaluation_failed` or `evaluation_timeout` and no scores.
The attempt still counts; detailed evaluator diagnostics remain private.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
