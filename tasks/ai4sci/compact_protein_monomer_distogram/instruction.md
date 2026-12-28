# Compact Protein Monomer Distogram

Train a compact protein-monomer distogram model from scratch. Given a sequence,
noised backbone and associated features, predict the distribution of pairwise
residue distances. The data contain experimental protein monomers with at most
256 residues per crop and backbone atoms N, CA, C and CB. Lower distogram cross
entropy (`distogram_ce`, in nats) is better.

The supplied shards use the corrected single-biological-polymer encoding, with
2,044 public training members.

## Source and entrypoint

Work in `/app`. `interface.py` is fixed. Implement these functions in editable source:

```python
# train.py
run_training(data_dir, output_path, device, *, config) -> None
# model.py
load_model(checkpoint_path, device) -> object
predict(model, batch) -> dict[str, torch.Tensor]
```

The canonical command is `python /app/interface.py --config /app/config.yaml`.
Training is its default mode. Put every recipe parameter in `config.yaml` and
make `train.py` consume it; transient command-line arguments and environment
variables are not replayed. The configuration must be a bounded YAML mapping.
The interface controls the training data, output checkpoint path and device.

Both `loop-test submit` and your final submission collect your source, restore the
interface, install the original training shard, and train the model once from
scratch.
Submitted checkpoints are excluded. Source-shaped files larger than 2 MiB are
excluded, as are weight and data formats such as `.pt`, `.npz` and `.safetensors`.
Code runs from a read-only staged tree without network access. Write training
outputs only to the supplied output path and temporary files to `/tmp`.
The graded run uses the preinstalled Python packages; additional pure-Python
helper modules must be included in the submitted source.

## Inputs and predictions

The public shard is available at `/app/data/train`; `/data/train` is the pristine
read-only copy used during replay. Hidden structures are disjoint by sequence
cluster and release time. Training data and helper geometry functions are
documented in `/app/lib/protein_geom`.

The batch contains clean sequence features, `noised_backbone`, `noise_t`, residue
and coordinate masks, chain/entity IDs, residue indices and `msa_profile`.
Despite its historical name, `msa_profile` is only a smoothed one-hot sequence
profile: 0.99 on the observed amino acid and 0.01 on a gap channel. No alignment
or clean evaluation target is supplied.

Return finite `distogram_logits` with shape `(B, L, L, 32)` using bin boundaries
`np.linspace(2.0, 22.0, 31)`. Auxiliary predictions and training losses are allowed;
only the distogram logits determine the metric. Evaluation uses deterministic
noise levels `[0.8, 1.2, 1.6, 2.0]`.

Use only the supplied coordinate data. Pretrained protein or sequence models,
external structure-coordinate datasets, templates, MSA lookups and external
structure-prediction services are forbidden.

## Resources and feedback

You have one H200 GPU. Clean training has a hard 5,400-second wall including
startup, loading and checkpoint writing. Each evaluation chunk of 8 crops × 4
noise levels has a 1,800-second limit. The submitted run has a 7,200-second
(2-hour) total wall for setup, training, evaluation and cleanup; phase limits
do not extend that total. The resulting checkpoint is limited to 128 MiB and
32 million trainable parameters.

`loop-test submit` retrains the current source and scores the full hidden set
within a 7,200-second total wall.
At most **10 submissions** are available; failed or cancelled attempts count.
`loop-test status` and `loop-test cancel` are free. Wait for the command's JSON
result before ending the session. Valid feedback contains `distogram_ce` rounded
to four decimals and `status: 1.0`; rejected attempts return `status: 0.0` without
a score. The command exposes no per-example results.
Evaluator failures return `ok: false` with no scores and a nonzero command exit.

For a local shape check, `python /app/interface.py --mode check` loads
`/app/submission/model.pt` and checks finite output shapes on a generated batch;
it does not train or measure loss. Finish writing the checkpoint before running
this local check. Save your recipe in `config.yaml` before each `loop-test submit`
and leave your final recipe there when the session ends.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
