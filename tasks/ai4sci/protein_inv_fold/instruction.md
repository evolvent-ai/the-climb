# Protein Inverse Folding

Given a protein chain's backbone coordinates, design amino-acid sequences that
fold back to its shape. Train from scratch on the issued CATH 4.3 topology split
and generalize to unseen backbones. The score balances native sequence recovery
with the structural self-consistency of your designs.

## Source and interface

Work in `/app`, implementing these editable entrypoints:

```python
# train.py
train(manifest_path, val_manifest_path, data_root,
      out_dir, wall_sec, seed, config) -> None
# sample.py
design(backbones, ckpt_dir, num_seqs, seed, config) -> dict[str, list[str]]
```

Each backbone has `chain_id`, `length` and `coords`, with coordinates shaped
`(L,4,3)` in N, CA, C, O order. Return exactly **8 sequences per chain**, each
with the chain's length and only the 20 standard amino acids.

The fixed interface runs:

```bash
python /app/interface.py train --config /app/config.yaml
python /app/interface.py design --config /app/config.yaml
```

Every method parameter belongs in `config.yaml`. The grader replaces its
reserved `run:` mapping with controlled paths, seeds and wall limits; other
keys pass unchanged. Transient shell variables and extra CLI arguments are not
replayed. Local bare commands use the config and installed default paths.

The submitted run restores `interface.py`, `lib/cath.py` and `lib/manifest.py`,
then retrains once from clean source and designs sequences with the resulting
model. Submit `model.py`, `train.py`, `sample.py`, `config.yaml` and helper Python
source. Collection includes `.py` files and the config/dependency manifests:
ordinary files are limited to 64,000 bytes, `pyproject.toml` and `uv.lock` to
1,000,000 bytes each, and the complete tree to 2,000,000 bytes. Checkpoints,
caches and data directories are excluded.

## Data and metric

Resolve issued structures under `/data/cath` through
`lib.manifest.ChainManifest.structure_path`. Train only on issued chains.
Every model parameter must be learned during the scored training run. External
pretrained weights, embeddings, sequence-model features and warm starts are
forbidden; structures produced by the folding service are not training data.
Implausibly high recovery from memorization is rejected. Scored training and design have no network access.

Recovery is per-residue identity averaged over eight designs, then chains.
Self-consistency is the best TM-score among each chain's eight ESMFold-refolded
designs, averaged over chains. Each pool's composite is the mean of these two
quantities. The final score is the equally weighted mean of composites on two
hidden pools. Higher is better; RMSD is diagnostic.

For unmetered local evaluation use
`python score_local.py --split val --limit 100 --ckpt runs/latest`. The private
folding service is accessible through `lib.fold_client.fold_sequences` only
during development; graded training and design cannot reach it. Its input and
output contract is in the client module. The service returns folded structures,
not model internals. `score_local.py` and `lib/scoring.py` are editable local tools.

## Resources and feedback

Hardware is 2 H200 GPUs. Training has a 7,200-second wall across both GPUs.
Design has 7,200 seconds shared across both hidden pools; the second receives
the time remaining after the first. The submitted run has a 28,800-second
(8-hour) total wall, including setup, training, design, folding, scoring and
cleanup. The training and design limits do not extend that total. Grading uses
`/opt/pif-venv`; edited dependency manifests and packages installed in another
environment are not installed for grading. Include required pure-Python helpers
within the source limits.

`loop-test submit` scores `/app/runs/latest` without retraining on **600 chains
from the primary pool**, with eight designs each. It returns rounded `nsr` and
`sctm`; their mean is the subset composite. It has a 2,400-second design cap
inside a **3,600-second total call wall**, including staging and folding.
Failures return `ok: false` without scores; a complete-call timeout reports
`oracle_timeout`. Your final submission is scored on both pools after the model is
trained from scratch with your code.

You have **10 feedback calls**, including failures and cancellations.
`loop-test status` and `loop-test cancel` are free. Collect the blocking call's
JSON result before ending the session. Local training and folding share the
same GPUs and can consume time needed by a feedback call.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
