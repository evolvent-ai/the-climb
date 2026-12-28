# Generalizable image quality assessment

Train a blind image-quality predictor on KonIQ-10k and maximize mean Spearman
rank correlation (SROCC) across seven hidden test sets. One set is in-domain;
six test generalization to other authentic photographs, smartphone images,
synthetic distortions, generated images and restoration outputs. Each set has
equal weight. A higher predicted scalar must mean higher perceived quality.

Public data is under `/app/data`: 7,046 KonIQ training images and 1,000
disjoint validation images, with `labels.npy`. Encoded image-byte arrays are
decoded by the provided interface. Edit `/app/train.py`,
`/app/quality_scorer.py`, `/app/config.yaml`, `/app/initialization.json` and
supporting source. The restored fixed `/app/interface.py` defines both modes:
`fit(train_dir, work_dir)` trains and writes the artifact under `work_dir`;
`QualityScorer.score(image) -> float` predicts one decoded uint8 RGB
`(H,W,3)` image at arbitrary resolution. Load expensive resources once in the
scorer constructor and resolve generated sidecars relative to its file.
Store generated sidecars using captured suffixes (`.py`, `.json`, `.yaml`,
`.yml`, `.toml`), such as learned JSON state, under `work_dir/.artifacts/`.
That directory is artifact output and is excluded from captured source. Keep
recipe JSON/configuration outside it. This also applies to local
`reproduce --out-dir .`. Binary checkpoints may be written directly under
`work_dir`.

Your final submission can include up to 16 MiB across at most 2,048 supported
source and configuration files. It starts with a fresh `fit()` on the public
training data. Symlinks,
hidden directories, top-level data and trained artifacts are not source inputs.
Existing checkpoints and caches are not restored. Source and configuration are
read-only during the rebuild; write fitted weights under `work_dir` and use
the supplied path arguments. Train only on the public KonIQ training split.
The clean fit has a hard 5,400-second cap; a failed or timed-out fit receives
zero reward. The subsequent complete hidden scoring pass has a cumulative
1,800-second cap. The full run has a 7,200-second (2-hour) total wall
for setup, clean fitting, scoring and cleanup; both phases must finish
within this total. Missing, malformed or non-finite predictions invalidate
scoring. Valid mean SROCC maps to a zero-to-four reward.

General-purpose pretrained encoders are allowed. `initialization.json` is a
JSON list of objects with `name`, `url` and `sha256` fields: a unique filename,
permitted HTTPS URL and lowercase SHA-256. At most 32 files and 20 GiB total are
allowed; Hugging Face model URLs must pin a full 40-character commit. The public interface specifies
the allowed hosts and exact schema. The grader verifies those files and mounts
them read-only at `IQA_INIT_DIR` for training and inference. Quality-trained
weights and cached quality-training results cannot be starting inputs; the
fresh `fit()` must produce them. For local experiments, download the same
initialization files and set `IQA_INIT_DIR` accordingly.

Predict quality from image pixels. Generative instruction-tuned multimodal
LLM/VLM scoring through prompting, captioning or logit reading is forbidden.
Do not identify hidden samples through external dataset lookups or retrieve
hidden metadata, grading code, reference solutions or test outputs.

For local validation run
`/app/.venv/bin/python interface.py evaluate --data-dir data/val`;
`reproduce` exercises a clean local training pass. `loop-test submit` scores
your current trained artifact on the complete hidden pool without retraining.
It returns rounded per-content-type SROCCs and `valid`, with no hidden labels,
images or dataset identities. Evaluator failures return `ok: false` with no
scores and a nonzero command exit. You have ten charged submits. Failures and
cancellations consume a call; `loop-test status` and `loop-test cancel` are
free. Each feedback call has a 1,800-second limit. Keep the session alive and poll until
feedback returns. Your final submission starts with a fresh `fit()` on the public
training data, so training variance can affect your score.

The environment provides one H100, 16 CPUs and 128 GiB RAM. Package installation in `/app/.venv` is available during research. For `uv`
package commands, set `UV_CACHE_DIR=/tmp/uv-cache`. Training
and scoring use installed dependencies in isolated workers with no external
network or grader access. All non-fixed starter choices may be replaced while
the public entrypoints and scientific data boundary remain valid.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
