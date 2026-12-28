# Unconditional Crystal Generation

## Objective and submission

Train an unconditional model of periodic inorganic crystals from scratch using
only the provided canonical MP-20 data. Generate atom types, fractional
coordinates and a lattice from random input, with no supplied composition or
target property. Maximize the **effective number of novel crystal structure
prototypes (`N_eff`)** discovered across a five-seed (`5 × 1,024 = 5,120`)
joint panel, combining thermodynamic stability, joint uniqueness, hull novelty,
strict structural-prototype novelty against `MP-20 train`, chemical/geometric
coverage recall, and elemental distribution balance.

Submit text source under `/app`. You may choose the representation, model,
objective and sampler. Any
fitted state must be produced from the permitted training split during the
scored run. The fixed `interface.py` defines the `Trainer` and `Generator`
classes, raw-validity checks and executable entrypoints:

```text
python3 interface.py train --config config.yaml
python3 interface.py generate --config config.yaml
```

Implement `interface.Trainer` in `train.py` and `interface.Generator` in
`generator.py`. Put method parameters in `config.yaml`; additional text source
files are editable. The reserved `run:` mapping supplies `data_dir`, `out_dir`
and `seed` for training, or `model_dir`, `n`, `seed` and `out_dir` for generation.
The verifier replaces this mapping with its own inputs. All other configuration
keys belong to your method.

`Trainer.train(data_dir, out_dir, seed)` initializes all fitted components and
writes everything needed for inference into the initially empty `out_dir`.
`Generator(model_dir=...)` loads that run's terminal artifacts, and
`generate(n, seed)` returns `n` raw `pymatgen.Structure` objects deterministically
for a fixed model and seed. Model artifacts must be regular files and real
directories; symlinks, hard-linked files and special files fail the run.

An optional `Trainer.prepare(data_dir, work_dir)` runs before training in a
separate subprocess. Use it for corpus conversion, caches or train-fitted
statistics. Declare `work_dir` on `train` to receive the populated directory:

```python
class Trainer(interface.Trainer):
    def prepare(self, data_dir, work_dir):
        build_cache(data_dir, work_dir)

    def train(self, data_dir, out_dir, seed, work_dir=None):
        fit_model(work_dir, out_dir, seed)
```

Preparation cannot write into the model directory, which must still be empty
when training starts. Its work directory is discarded between runs. Each phase
can write only to its supplied work/output directory and `/tmp`; source and the
initial working directory are read-only. `HOME` and `XDG_CACHE_HOME` point into
`/tmp`. Place framework logs, caches and checkpoints accordingly.

For your final submission, the fixed files are restored and your source is staged.
Your code trains once from scratch in a new model directory. Only the model state
at the end of training is scored. Existing weights, archives,
caches and model directories are excluded. The staged source limit is 4 MiB,
with 512 KiB per file and 256 KiB for `generator.py`. Accepted suffixes are
`.py`, `.yaml`, `.yml`, `.json`, `.toml`, `.txt`, `.md`, `.c`, `.cc`, `.cpp`,
`.h`, `.hpp`, `.cu`, `.cuh` and `.sh`. Top-level data/model/checkpoint/cache/output
directories and hidden or virtual-environment directories are excluded; nested
source packages may use names such as `data` or `models`. Elsewhere in `/app`,
symlinks, special files, hard-linked source files and exceeded size limits
reject the submission.

The verifier checks `train.py`, `generator.py` and their transitive local import
closure. Missing or unparseable source, a local symlink resolving outside
`/app`, or a closure exceeding 200 local modules fails the run. Imports of
`mattersim`, `chgnet`, `mace`, `matgl`, `mattergen.evaluation` or
`crystaldiff.evaluation` are forbidden, including imports inside functions or
`try` blocks. The installed scientific Python environment is fixed; dependencies
present only in a participant-created virtual environment are unavailable in
the clean rerun.

## Data and scientific boundary

The pinned read-only dataset is installed at `/data/mp20`, also available via
`/app/data/mp20`. It contains `train/structures.csv`, `val/structures.csv` and
`manifest.json`. There are 27,136 training structures, 9,047 validation
structures and 9,046 withheld test structures, for 45,229 total. Both released
CSVs use these columns:

```text
material_id, formation_energy_per_atom, dft_band_gap, pretty_formula,
e_above_hull, elements, cif, spacegroup_number, dft_bulk_modulus,
dft_poisson_ratio, dft_mag_density
```

Training structures and their released annotations may supply gradients,
augmentation, auxiliary supervision and fitted priors or statistics. Empty
property cells represent missing values. Validation may be used for
non-gradient diagnostics, scheduling and a method-declared stopping decision;
it cannot supply training examples, augmentation, fitted statistics or
checkpoint selection/restoration. Only the model state at termination is
eligible. Do not use external structures or labels, or statistics derived from
either.

Every fitted component must be initialized in the scored run. Resume,
fine-tuning, warm starts, transferred weights or optimizer state, external
checkpoints, and fitted teachers are forbidden. Generation must use the same
run's terminal state. Do not use an external energy, stability, hull or novelty
oracle during training or sampling, or an independent property/energy model
to rank an oversized pool. Property-driven oversampling and selection are
forbidden. Jointly trained guidance and internal numerical retries are allowed
when based only on training data and within the generation wall; each requested
trajectory must map directly to one returned crystal.

## Resources and timing

The final clean run has a **21,600-second (6-hour) total wall**, including setup,
preparation, training, generation, evaluation, cleanup and results. It receives
4 NVIDIA H200 GPUs and 64 CPU cores, corresponding to 16 host threads per
training rank. Phase limits are:

- Preparation: 900 seconds.
- Training: 7,200 seconds of fitting, plus a bounded 1,200-second allowance for
  distributed startup and writing the terminal checkpoint.
- Generation: 3,600 seconds per batch of 1,024 structures.
- Evaluation: up to 21,600 seconds per batch.

Every phase must meet its own limit and the complete run must finish within the
total wall. These limits are not additive allocations. Preparation and training
are separate subprocesses and are killed at their respective walls. A preparation
overrun fails the run. Unfinished or unstarted generation/evaluation batches at the
total deadline fail the panel.

Five generation seeds use one trained model. By default the batches run
concurrently, with one visible GPU each and a 2+1+1+1 distribution across the
four GPUs. Set `generation.gpus_per_seed: 4` in `config.yaml` if one batch needs
all four GPUs; these batches run sequentially by default. Supported values are
`1` and `4`. Set `generation.max_concurrent_seeds` to an integer from 1 to 5 to
control concurrency. A value of 5 permits five four-GPU batches to share the
same devices. Memory and time limits remain shared; these settings do not
change the training allocation. Every batch gets its own configuration and
output directory.

After generation finishes, all five evaluation batches are relaxed concurrently
with the same 2+1+1+1 GPU allocation, then aggregated jointly across all 5,120
requested slots. A batch or aggregation timeout makes the panel score
zero. Evaluation cost depends on emitted structures, including atom count and
refinement difficulty. A structure-local refinement failure affects only that
slot; it remains in the denominator.

## Outputs and score

Return ordered, full-occupancy periodic structures with 1–20 atoms per cell.
Allowed atomic numbers are 1–84 except He, Ne, Ar, Kr, Xe, Tc and Pm. Dummy
atoms, vacancies, partial occupancies and disorder are invalid. Raw validity
also requires finite coordinates, cell volume at least `1 Å³` and minimum
periodic interatomic distance at least `0.5 Å`.

For each requested batch, exactly 1,024 outputs is the complete response.
Missing, malformed, raw-invalid and structure-local evaluation-failure slots
score zero within the fixed denominator. Returning more than requested fails
the run. A global training, generation or evaluation failure or timeout gives
scientific score zero. Missing/corrupt trusted assets and trusted setup or
result-finalization timeouts are infrastructure failures without a scientific
score.

The headline score is **`effective_novel_prototypes` (`N_eff`)** in **[0, 5120]**,
with higher better. All five 1,024-structure generation seeds are relaxed with
the frozen MLFF potential and evaluated **jointly** (`N_req = 5,120`):

1. **Joint S.U.N.**: keep relaxed structures that are thermodynamically stable
   against the frozen MP2020-corrected reference hull (`E_hull <= 0.1 eV/atom`),
   **jointly unique** across all 5,120 slots (preventing cross-seed template
   reuse), and novel against that reference hull. Stability is this evaluator's
   computational judgment; it is not DFT or experimental validation.
2. **Strict prototype novelty (`passed`)**: anonymize all sites to identical
   species (`"H"`) before primitive reduction and filter out any structure that
   matches `MP-20 train` under *any* of: (a) species-blind primitive/supercell
   `StructureMatcher` (`ltol=0.2, stol=0.3, angle_tol=5°`), (b) species-blind
   `spglib` anonymous AFLOW/Wyckoff prototype label (`symprec=0.1`), or
   (c) species-blind point-defect sublattice embedding into an `MP-20 train`
   primitive cell or supercell (`det <= 21`) with 1–2 site deletions,
   insertions, or displacements preserving at least 75% of intact parent sites
   (`ltol=0.12, stol=0.18, rms <= 0.12, angle_tol=4°`). Cells with extreme
   lattice aspect ratio (`c/a > 5.0` on either the Niggli-reduced or
   `H`-primitive cell) are excluded from `passed`.
3. **Deduplicated novel prototypes (`n_proto`)**: count distinct anonymous
   AFLOW/Wyckoff prototype labels within `passed` (each new prototype counts once).
4. **Coverage & elemental balance (strictly on `passed`)**: multiply by
   fingerprint coverage recall `COV-R(passed -> R)` at cutoffs `(3.5, 4.0)` and
   elemental balance `1 - JSD_elem(passed || R)` (base-2 Jensen-Shannon
   divergence on atom-weighted element frequencies), with no hard anti-collapse
   thresholds:

```text
passed = stable AND unique_5120 AND novel_ref AND novel_proto_train
n_proto = |{ af_anon_0.1(x) : x in passed, af_anon_0.1(x) is not None }|
N_eff = n_proto * COV-R(passed -> R) * (1 - JSD_elem(passed || R))
score = round_half_even(N_eff, 4)
```

For final verification, the reference distribution `R` is the withheld **MP-20
test** split (9,046 structures); for `loop-test` feedback, `R` is the **MP-20
val** split (9,047 structures) so the withheld test split cannot be probed.
Raw-to-refined RMSD and legacy per-seed S.U.N. are diagnostic only; a high or
undefined RMSD does not change the score. A higher final `N_eff` score never
receives a lower final reward.

## Feedback

`loop-test submit` snapshots `/app/model` and evaluates five batches of 1,024
samples using the current source, without retraining. The snapshot must contain
only regular files and real directories, with no symlinks or hard links, at
most 20,000 files and at most 8 GiB. For your final submission, the generator is
trained from scratch with your code. Both runs use the same source staging,
generation scheduler, validity rules, MLFF relaxer, hull, and `N_eff` formula
(with `R = val` for `loop-test` and `R = withheld test` for final verification).
It returns only `crystal_generation`, `correctness`, and (when defined)
`rmsd_mean`.

You have **10 feedback calls**, including failures and cancellations.
`loop-test status` and `loop-test cancel` are free. Each call has a
**10,800-second wall**, including 300 seconds for cleanup and returning results.
Per-batch generation/evaluation limits also apply, bounded by the remaining
call wall. Candidate failure returns `crystal_generation: 0`; infrastructure
failure returns `ok: false` without scores. Wait for the JSON result before
ending the session.

For local training through `python3 interface.py train --config config.yaml`,
include this reserved block in your config:

```yaml
run:
  data_dir: /data/mp20
  out_dir: /app/model
  seed: 0
```

For your final submission, this mapping is replaced, training starts from your
submitted source, and generation uses fresh seeds.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
