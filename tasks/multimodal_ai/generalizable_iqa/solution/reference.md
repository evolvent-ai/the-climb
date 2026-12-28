# Generalizable IQA references

The task fits a blind image-quality predictor using only public KonIQ training
and validation data, then measures mean Spearman rank correlation on seven
fixed test families. General-purpose initialization is allowed. Quality-trained
initialization, external IQA training images and generative VLM quality scoring
are outside the contract. The participant submits reproducible source and
initialization pins; final verification starts a clean fit.

The fixed public split has 7046 training and 1000 validation images. Test
families contain 402 KonIQ, 400 KADID, 174 CSIQ, 233 LIVE-Wild, 597 AGIQA,
928 PIPAL and 445 SPAQ images. Family correlations receive equal weight. Test
sampling uses seed 20260926 and excludes every historical test filename and
exact encoded image byte sequence. Six families preserve source encoded bytes,
with lossless BMP conversion; SPAQ caps the shorter side at 512 without
upsampling and stores PNG. `tests/pool_manifest.json` binds prepared pixels,
labels and names. This is one fixed population, not seven independent studies.

| Source | Default-seed anchor | Recipe |
|---|---:|---|
| Starter | 0.150945 | Fitted hand-feature ridge model |
| L1 | 0.740625 | SIND with general-purpose CLIP B/16 |
| L2 | 0.767778 | Official single-dataset LIQE with CLIP B/32 |
| L3 | 0.823587 | Two-encoder SigLIP2-SO400M-NaFlex + DINOv3-L/16 ensemble with 42-op synthetic degradation ordering |
| L4 | 0.873587 | Dynamic empirical stretch proxy `max(L3+0.05, min(0.85, L3+0.20))`; no runnable rung |

L1 uses global CLIP tokens and local mini-patch mosaics, scene-balanced sampling,
robust alignment and EMA validation selection. Two 64-image microbatches provide
an effective batch of 128 on one H100. Its inclusive upstream loop executes
36 passes. The compact implementation preserves published transforms and the
scene loss; retained equivalence receipts compare predictions and gradients
with official code. Deterministic algorithms and cuBLAS configuration are part
of the recorded training runtime.

L2 retains the official KonIQ-only recipe: five quality prompts, pairwise
fidelity loss, full CLIP fine-tuning, six epochs of 200 steps and batch 32.
Crop logits are averaged before the quality softmax. Small images use all
distinct available crops. Shared training/inference code is in `common/`.
L3 is a self-contained two-member fine-tuned vision encoder ensemble (`SigLIP2-SO400M-NaFlex` 0.7 +
`DINOv3-L/16` 0.3) trained on public KonIQ-10k with 42 synthetic degradations (including
general-purpose `TAESD`/`TAESDXL` training-time distortion augmentations) and KonIQ-calibrated
full-reference ranking supervision (mean 7-family SROCC `0.823587`, dynamic L4 proxy `0.873587`).
Shared LIQE code in `common/` is used by L2.

L1 and L2 calibration uses five complete training seeds, 20200626 through
20200630, on that same population, anchored at the preselected seed 20200626
(minimum paired L2-minus-L1 is 0.018811, clearing the 0.01 tolerance on every
seed). L3 is anchored from a complete training and seven-family scoring run on
the same fixed seed-20260926 pool (`0.823587`, `+0.055809` over L2). Archived
calibration receipts and historical protocol records remain in the immutable
evidence archive.

`solve.sh` installs source, configuration and initialization manifests. The
verifier trains under the shared executor for at most 5400 seconds and scores
all families within 1800 seconds on one H100. The worker sees pixels and emits
one finite scalar per image. Grader-only labels, metric code and initialization
verification remain outside the candidate. Failure in any family invalidates
the whole evaluation. Feedback scores the current artifact; final grading
rebuilds it from clean inputs.

Current scores and original signatures live in uniform
`tests/ladder/l*/meta.yaml`. The current installation binding preserves original
evaluation hashes and receipts while validating current source and the bounded
source transformation.
Source review,
installed-image verification and scientific qualification retain their separate
scopes.

Primary sources: [SIND](https://github.com/ZachL1/SIND/tree/712d0e9f8be615cf15936ff2a5f63691dec19b13),
[LIQE](https://github.com/zwx8981/LIQE/tree/a64655f7b84b9543b513394472851884cde5b257),
and [CLIP-IQA](https://github.com/IceClear/CLIP-IQA/tree/061fd3c7b1b40839959777897c764792760d693c).
See [the task README](../README.md#credits-and-sources) and retained notices for source/data licenses.
