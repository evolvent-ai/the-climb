# Molecular Activity Prediction

## Objective

Predict the issued experimental activity target from molecular structure. Build
your method using only the provided training observations and maximize the mean
R² across seven hidden experimental groups. Every group has equal weight.

You choose the molecular representation, architecture, and training procedure.
The starter predicts the training-target mean. Replace it with a method that
generalizes to unseen molecules while fitting within the resource contract below.

## Deliverable

Submit source and configuration under `/app`. The public interface is one fixed
file:

- The original, fixed `interface.py` is restored before every check and the submitted run.
  It defines the executable entrypoint and validates prediction outputs.
- `solution.py` implements the three functions below. Additional implementation
  modules and local debugging tools are editable.
- `config.yaml` holds your method parameters.
- `pyproject.toml` and `uv.lock` declare and pin your dependencies. Keep both in
  sync; `runtime.extra` in `config.yaml` selects the `gpu` or `cpu` extra.
- Keep `assets.json` exactly `{"schema_version": 1, "assets": []}`.

The fixed interface calls:

```python
prepare(train_csv, out_dir, seed, config) -> None
train(train_csv, prepared_dir, out_dir, wall_sec, seed, config) -> None
predict(smiles, ckpt_dir, seed, config) -> sequence[float]
```

Use `prepare` for any deterministic preprocessing; fit preprocessing statistics
only on the issued training table. Model optimization belongs in `train`. `train`
initializes every learned component from scratch and writes its final model and
all preprocessing state needed for inference to a fresh `out_dir`.

`predict` receives only an ordered list of SMILES, with no source IDs or row
identifiers. Return one finite number per molecule in the same order, on the
issued target scale. Reverse any internal target normalization first. The
prediction seed may differ from the saved model's training seed; the checkpoint
must remain loadable in that case.

The executable entrypoints are:

```bash
python interface.py prepare --config config.yaml
python interface.py train --config config.yaml
python interface.py predict --config config.yaml
```

The reserved `run:` mapping carries execution paths, seed, and wall limit. For a
local invocation you supply these values; relative paths resolve against `/app`.
`loop-test` and your final submission each supply their own values for this
mapping. Every other configuration key is passed unchanged. A standalone
`predict` invocation also needs `run.smiles_file`, containing
`{"smiles": ["..."]}`, and `run.predictions_file`.

Use dedicated directories for local `prepared_dir`, `out_dir` and `ckpt_dir`.
They may have nondefault names, such as `experiments/latest`, but must not contain
recipe source or configuration. These declared artifact subtrees are excluded
from submitted source. `/app` itself, its ancestors and required recipe files
are rejected as output directories. Absolute output paths outside `/app` remain
valid for local use and are outside its source snapshot.

During checks and final reproduction the staged source tree and its working
directory are read-only. Use the provided output directories for persistent
artifacts and `/tmp` for temporary work. Set framework log and cache directories
explicitly. Prediction must work from the copied checkpoint and staged source,
without relying on your development environment or an earlier preparation cache.

## Data

Use only `/app/data/train.csv`: **4,181 observations on 4,150 molecules**, globally
shuffled. Its columns are `sample_id`, `smiles`, and `target`. Identifiers are
opaque row keys and are not model inputs. No separate development set or
experimental-source labels are issued. Training and hidden-test molecular
connectivity groups do not overlap.

Targets have been harmonized using training observations only. Predict the issued
`target` scale; the private evaluator reverses the harmonization within each
experimental group before scoring. The hidden test contains **667 observations**.

Do not use any source outside the issued data to establish which published dataset
a molecule came from, and do not retrieve or infer target values by matching
structures against external datasets, literature tables, or supplementary files.

Everything you derive from the issued data alone is allowed. This includes
deterministic molecular features computed from each supplied SMILES, graph
descriptors, and unsupervised grouping or clustering of the issued molecules,
together with any modelling that conditions on such groups. The restriction above
is about importing outside information, not about structure you recover from the
data you were given.

## Resource contract

The agent session lasts **12 hours**. The final clean run receives:

- **one NVIDIA H200 GPU**, 32 CPU cores, 256 GiB RAM, and 256 GiB storage;
- 1,800 seconds for preparation, including fresh dependency installation;
- **7,200 seconds for training**, including export of the final model;
- 1,800 seconds for prediction;
- 300 seconds for scoring;
- a **14,400-second (4-hour) total wall-clock limit** for the entire submitted run.

Each phase is limited by the smaller of its own upper limit and the remaining
total wall. These limits do not add extra time to the total. Finish all declared
training and checkpoint writing within the training wall; a timeout or malformed
prediction vector fails evaluation. All learned components share this budget.

Both `loop-test` and your final submission install hash-checked library wheels into a fresh
environment from your submitted lock. Packages installed only in your interactive
shell are not part of that environment. Execution workers have no external
network access; external model or data assets are not retrieved.

## From-scratch and checkpoint rules

Train every learned component from scratch on the issued training observations.
External datasets, pretrained representations, pretrained weights, downloaded
model files, and warm starts are forbidden.

During research, you may use local validation on the issued training observations
and the budgeted `loop-test` quality feedback to revise your source, method,
hyperparameters, training duration, and ensemble membership or weights.

Before submitting, fix the source and configuration, including training
duration, ensemble membership, each member's settings, and combination weights
chosen during research. Training several members inside `train` is allowed,
including several internal random seeds of one method, provided all members are
trained from scratch within the shared training budget.

Use the **final checkpoint** of that declared training procedure. During final
retraining, do not use validation or hidden-test scores to choose candidates or
earlier checkpoints, change the configuration, or select or reweight ensemble
members. The fixed training procedure may still fit model parameters and make
deterministic feature or optimization choices using the issued training
observations alone.

For your final submission, the fixed interface is restored and a clean copy of
your source is staged with the supplied training table. Your code runs `prepare`,
then `train` once from scratch with a fixed seed supplied by the task. The
resulting model is scored on the complete hidden test.
Your local checkpoints and feature caches are excluded from the
final submission.

Model formats are unrestricted; the grader copies regular files and never
unpickles candidate models itself. Source is limited to **16 MiB per file and
64 MiB total**. Prepared artifacts and models each have a **20 GiB** cap. Symlinks
and special files are rejected.

## Headline metric

The primary metric is the arithmetic mean of R² over the seven hidden
experimental groups:

```text
headline R² = sum(R² for each experimental group) / 7
```

Within one group, R² is the coefficient of determination taken against that
group's own mean. For a group holding observations `i` with measured values `y_i`
and your predictions `p_i`:

```text
R²_group = 1 - sum((y_i - p_i)^2) / sum((y_i - mean_y)^2)
```

`mean_y` is the mean of the measured values of that group alone. It is never
taken across groups, and your predictions never enter it. Both `y_i` and `p_i`
are on the group's own native scale: the evaluator reverses the harmonization
described above before applying this formula. The denominator depends only on the
hidden labels, so R² has no lower bound, and a group whose measured values had no
spread would leave it undefined.

Each group has equal weight regardless of its sample count. Negative R² values
are retained. All 667 hidden observations must receive finite predictions.
Higher is better; auxiliary metrics are diagnostic only.

## Feedback and local commands

`loop-test submit` scores the current model at `/app/runs/latest` on all 667
hidden observations. It restores the interface, reconstructs dependencies and
copies the model; it does not call `prepare` or `train`. Save all inference
dependencies in the checkpoint or submitted source. Modules inside `.venv`,
`runs`, `data`, `assets`, `checkpoints` or `node_modules` are excluded from staging.

You may make at most **10 feedback calls** during research, including failed,
timed-out and cancelled calls.
`loop-test status` and `loop-test cancel` are free. Each call has a **2,700-second
total wall**, with environment setup and prediction capped at 1,800 seconds each and
scoring at 300 seconds, all constrained by the remaining total wall. Collect
the command's JSON result before ending the session. Keep source, config and
checkpoint unchanged while it runs. Errors return `ok: false` and a nonzero exit.

Successful feedback contains `r2` and, when defined for every group, `spearman`,
both rounded to four decimals. Use only these returned aggregates for hidden-test
feedback; hidden labels, group-level results, and private grader contents remain
off limits.
`loop-test submit` scores your saved model. Your final submission is scored on a
model trained from scratch with your code.

For local entrypoint calls, a `run:` mapping may contain:

```yaml
run:
  train_csv: data/train.csv
  prepared_dir: runs/prepared
  out_dir: runs/latest
  ckpt_dir: runs/latest
  seed: 0
  wall_sec: 7200
```

Run `python interface.py prepare --config config.yaml`, then
`python interface.py train --config config.yaml`. The optional
`python score_local.py --config config.yaml --ckpt runs/latest` reports
training-fit diagnostics, not hidden-test generalization.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
