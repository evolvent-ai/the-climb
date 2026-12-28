# ConStellaration reference methods

These are maintainer references for the P2/P3 task. Harbor uploads `solution/`
only for an oracle reference run; the ordinary participant image contains the
public workspace from `environment/`, not these reference tools or manifests.
`public_reference` names the public origin of the L2 inputs.

## Evaluation and signed ladder

The current protocol is `eval_only` / `source_rerun`. Feedback and final grading
restore the fixed `interface.py`, execute `solve(config)` offline under the
pinned grader venv with a 600-second cap, atomically install the result at
`/app/submission.json`, then capture and normalize it independently. The scored
worker sees read-only `/app`, the grader venv and writable `/output`; research
inputs under `/data` and `/opt/constellaration-src` are unavailable there.

`tests/pipeline/step_3_scorer.py` owns the trusted JSON and metric checks. It
launches sibling `score_driver.py` under `/opt/constellaration-venv`; the driver
recomputes high-fidelity physics with one numerical thread per boundary, at
most 16 workers and an 1800-second cap per boundary. Structurally invalid
submissions fail as a whole. Physics failures give P2 zero or omit the affected
P3 member. The aggregate remains
`0.5 * p2_score + 0.5 * min(p3_hypervolume / 200, 1)`.

There is no hidden instance set. Public source, the pinned research dataset
and public internet are available during research. The task gives 48 CPUs,
192 GiB RAM, no GPU and 43200 seconds. Ten feedback calls each have a
3600-second cap; final verification has a separate 7200-second cap. The
editable research venv is outside the trusted grading chain.

`tests/ladder/spec.json` and `tests/ladder/l1..l4/meta.yaml` retain the scoring
configuration, measured anchors, signatures and provenance. Only the candidate
is scored live; reference anchors use the precomputed signed prefix.

| Rung | Reference | Signed score | Full-precision measured replay |
|---|---|---:|---:|
| Baseline | Rotating-ellipse starter; structurally valid, physically infeasible | `0.0` | `0.0` |
| L1 | Official paper-team ALM-NGOpt artifact, one P2 and four P3 boundaries | `0.539851676` | `0.5398516755436917` |
| L2 | Public leaderboard P2 top and greedy best-32 P3 subset | `0.761561127` | `0.7615611274941203` |
| L3 | Maintainer ensemble, reconstructed from the derivation manifest | `0.774134687` | `0.7741346871077082` |
| L4 | Score ceiling, gamma = 1.0 | 1.0 | — |

The absolute tie tolerance is `0.005`; each adjacent gap exceeds it. L2 is the
recorded retrieval ceiling within that tolerance. L3 was signed through the
maintainer-ensemble route on 2026-07-25, not from a single successful agent
trajectory. The historical formal runs and their failures remain in the
unchanged L3 metadata and the immutable record below. Their protocol labels
refer to their original instruction editions and do not establish an
observation of the current jailed `solve()` contract.

## Reproduce a signed reference

In a prepared task sandbox with `/solution` uploaded, select a rung through
the existing oracle entrypoint:

```bash
TASK_ORACLE_RUNG=l1 bash /solution/solve.sh
TASK_ORACLE_RUNG=l2 bash /solution/solve.sh
bash /solution/solve.sh  # default: l3
```

The entrypoint installs the selected artifact and checks it with the fixed
public interface. It leaves the starter `solve.py` loading that artifact for
the subsequent scored rerun. Expected ladder rewards are 1, 2 and 3
respectively, up to floating-point horizon rounding. Its L2 fallback when an
L3 manifest is absent remains intact. A no-op reference remains at zero.
Every materializer requires research-phase public network access, or a verified
L3 cache; candidate feedback and final scoring perform no reference-network I/O.

L1 uses `L1/materialize_l1.py` to fetch the two official result rows at
`proxima-fusion/constellaration-bench-results@adc1dd08bc10739a4cc2176d884f46b23aad04eb`
and verify their raw SHA-256 values. The signed artifact, its boundary hashes
and the exact measured breakdown are recorded in `tests/ladder/l1/meta.yaml`.
The paper's rounded P2 `0.431` and P3 hypervolume `130.0` are literature values;
the signed rung uses the measured replay above. This is an artifact anchor:
the published campaign used about 96 vCPUs for 34 hours on P2 and four
15–24-hour P3 runs, so it is not a same-budget reproduction claim.

L2 uses `public_reference/materialize_reference.py` and
`public_reference/reference_manifest.json`. The manifest binds the same fixed
results revision, raw row sizes and hashes, decoded rows and `boundary_json`,
the full 200-boundary P3 collection, all 32 selected indices and boundary
hashes, and the final fixed-interface output. Requests start at Hugging Face
HTTPS, redirects remain HTTPS, reads are bounded, and integrity or schema
failure exits nonzero. The materializer validates the full source collection
before selecting members, holds the fetched payloads in memory and atomically
installs the canonical artifact. A verification-only replay from the source
checkout is:

```bash
python3 tasks/simulation/constellaration/solution/public_reference/materialize_reference.py \
  --verify-only \
  --interface tasks/simulation/constellaration/tests/_handout/interface.py
```

Its expected artifact is 109769 bytes with SHA-256
`a42603358f496809d2ccc5d7b2c5dbb93601cbec16a188fa31dec1ca3f6a5cc4`.
199 of
200 public boundaries evaluated, 92 feasible, one `boundary_194` worker OOM,
and selected hypervolume `177.4089057454735`. The selection is greedy, not a
certified optimal subset. Stored upstream metrics do not determine scoring.

L3 uses `L3/materialize_l3.py` and `L3/l3_manifest.json`: 96 nodes, including
41 verbatim roots in five files from three pinned public dataset revisions,
reconstruct one P2 and 32 P3 members. The selected graph uses `hf_verbatim`,
`blend`, `path` and `linsecant_dilate`; exact floating-point expression order,
parameters and every expected node hash remain in the manifest and code.
The forge combined public-source harvests, interpolation, path bisection and
exact hypervolume subset selection. Its P2 is the recorded public-ray
incumbent; the higher, RNG/gradient-dependent P2 result was excluded because
it could not be reconstructed by the manifest.

L3 reads each pinned file over HTTPS or from a size/hash-checked cache and
checks every reconstructed node. `--from-cache` accepts source subtrees
`br/`, `bs/`, `tr/`, or explicit `SOURCE=PATH` roots; missing cache entries
fall back to HTTPS unless `--offline` is set. `--verify-only` checks the
reconstruction without writing; `--verify-pool` additionally compares an
available original pool. The historical materializer output hash
`ecbc69978dd0c7398177ed24d45615182f8815f20f219aa98ee06bc2fe6b5421`
is for its compact JSON bytes. The fixed interface reserializes the same
boundary values before scored capture. Raw source hashes, compact boundary
hashes and fixed-interface artifact hashes describe distinct byte contracts.

## ALM method driver

`L1/run_alm.py` and `L1/assemble_submission.py` retain the task-adapted
augmented-Lagrangian/NGOpt method. They are separate from the exact signed
artifact replay. Inside a prepared image, a fresh parts directory keeps
campaigns independent:

```bash
mkdir /app/runs/alm-seed123
/app/.venv/bin/python /solution/L1/run_alm.py --problem p2 --budget-hours 6 --seed 123 --out-dir /app/runs/alm-seed123
/app/.venv/bin/python /solution/L1/run_alm.py --problem p3 --budget-hours 6 --seed 123 --out-dir /app/runs/alm-seed123
```

The driver imports the pinned upstream objective, constraint and ALM state
updates, captures outer iterates, and assembles the canonical artifact after
each problem. Its P3 sweep uses aspect-ratio bounds 6, 8, 10 and 12 and a greedy
hypervolume subset of at most 32. It seeds once per invocation; upstream
reseeds each aspect-ratio case. Time-based stopping changes the number of
NGOpt evaluations, and an in-flight evaluation or executor shutdown can exceed
the requested best-effort budget. P2 uses low fidelity and P3 very low fidelity;
the grader recomputes high fidelity, which can reject marginal boundaries.
These adaptations do not regenerate the exact signed L1 artifact.

Assembly retains the completed counterpart when the other problem reruns.
After interruption, recover existing parts with
`/app/.venv/bin/python /solution/L1/assemble_submission.py --parts-dir /app/runs/alm-seed123 --output /app/submission.json`.
Do not reuse a campaign directory for an independent run.

## Sources and horizon

The source is Proxima Fusion's MIT-licensed ConStellaration at
`112b20ae07193910d467d26033fe51022e641b9f`. Credit: Santiago A. Cadena et al.,
*ConStellaration: A dataset of QI-like stellarator plasma boundaries and
optimization benchmarks*, NeurIPS D&B 2025,
[arXiv:2506.19583](https://arxiv.org/abs/2506.19583),
DOI `10.48550/arXiv.2506.19583`. The original source license and notices are
retained in the gitlink checkout installed at `/opt/constellaration-src`.
The [task README](../README.md#sources-and-licenses) records the research
dataset revision, card authors and installed license/card locations.

The leaderboard reference manifests carry source identities, hashes and
arithmetic recipes. Their coefficient payloads remain at the upstream
services. The audited repositories did not prove an explicit off-platform
redistribution grant; `reference_manifest.json` preserves that license state.
The observed `davidkh` label identifies a public row, not verified personhood
or method authorship. L2 anchors the artifact replay; its generating method
has no public writeup.

L4 follows from the [score definition](../tests/ladder/l4/PROOF.md). Each of the two terms is bounded by one before averaging. Feasibility at that endpoint remains open.

## Release-gate receipts

Original measurements, signatures, source hashes, calibration failures,
prior image identities and release receipts are preserved byte for byte at
commit `f6d04ca5bde4b316c7c9b97374d9305d91342b24`, under this task's
`solution/` paths:

| Original path | Immutable record |
|---|---|
| `reference.md` | [Full measurement and release record](git:f6d04ca5bde4b316c7c9b97374d9305d91342b24:tasks/simulation/constellaration/solution/reference.md) |
| `L1/README.md` | [ALM method and budget record](git:f6d04ca5bde4b316c7c9b97374d9305d91342b24:tasks/simulation/constellaration/solution/L1/README.md) |
| `L2/README.md` | [L2 interpretation](git:f6d04ca5bde4b316c7c9b97374d9305d91342b24:tasks/simulation/constellaration/solution/L2/README.md) |
| `L3/README.md` | [Forge and calibration record](git:f6d04ca5bde4b316c7c9b97374d9305d91342b24:tasks/simulation/constellaration/solution/L3/README.md) |
| `public_reference/PROVENANCE.md` | [Source audit and selection record](git:f6d04ca5bde4b316c7c9b97374d9305d91342b24:tasks/simulation/constellaration/solution/public_reference/PROVENANCE.md) |

References in retained signed metadata to these original paths resolve to
that immutable snapshot. The source archive is available locally with
`git show <commit>:tasks/simulation/constellaration/solution/<path>`.
The current deployment identity is declared in `task.toml`; a file move or
matching source hash alone does not qualify an image or create a measurement.

Keep `TASK_SCORE_WORKERS=16`, the independent grader venv, source/data pins,
and the jailed solve/capture boundary. A scientific stack change requires
measured replay and re-signing. Reassess the public retrieval ceiling before
a new scientific release. Preserve `[metadata.evaluation]` when editing
`task.toml`; `harbor task update` drops those extension fields.
