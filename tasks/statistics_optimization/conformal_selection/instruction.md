# Conformal Selection

Select target observations whose outcomes are at least `outcome_threshold`.
Maximize discovery recall while controlling false discovery rate (FDR) under
unknown covariate shift. Labeled training and calibration samples come from the
source population; auxiliary covariates and discovery observations come from
the target. The conditional outcome law is shared, but the density ratio is
unknown and target labels are unavailable.

Implement the discovery procedure in `/app/candidate.py`. Read
`/app/interface.py` for the callable entrypoint and `/app/contract.py` for the
input/output schema, both FDR operating points and index validation. Auxiliary
target covariates are unlabeled and the target-label budget is zero.
Put method settings in `/app/config.yaml`; you may add source modules under
`/app`. Scoring captures and reruns your source, restoring the fixed
`interface.py`, `contract.py`, `evaluate.py`, `simulator.py`, `metrics.py`,
`protocol.py` and `problem_description.txt`.
Scoring relocates captured files to a read-only directory. Resolve bundled files
relative to `__file__` and use `/tmp` for temporary writes.
Captured files are non-executable; invoke helper scripts through an interpreter.

Each dataset runs in a fresh process with one CPU. You have 16 CPUs,
64 GiB RAM and no GPU; sixteen datasets run concurrently. Use the supplied seed;
state does not persist between calls. Scoring runs
offline with the pinned scientific Python runtime and dependency lock; packages installed in your development
environment are not used. Submission files must be regular files: at most 4,096 files,
16 MiB per file and 64 MiB total. `candidate.py` is limited to 2,000,000 bytes
and `config.yaml` to 64 KiB.

## Evaluation

The public `/app/simulator.py` defines 36 development settings across six binary,
count and continuous outcome families, with two overlap and sample-size regimes
plus correlated, heavy-tailed and sparse 48-dimensional settings. Protected
evaluation adds 8 undisclosed settings from nonlinear, heteroskedastic, skewed,
and mixture conditional outcome laws $P(Y \mid X)$ under undisclosed
covariate-shift mechanisms while preserving shared $P(Y \mid X)$ across source
and target, for 44 total settings.
Each protected panel has 2,560 independent datasets per setting and 32 repeated
calls with fresh candidate seeds for stability: 112,640 independent datasets and
114,048 calls. Feedback and final evaluation use separate deterministic panel
roots so feedback never queries final datasets.

The grader recomputes each dataset's false discovery proportion and recall:

```text
FDP = false selections / max(number selected, 1)
recall = true selections / max(number of true targets, 1)
metric = 0.8 * mean(family mean recall) + 0.2 * min(cell recall)
```

A cell is one setting/FDR-level pair. Each family has equal weight; its mean
averages settings and both FDR levels. Expected FDP is tested against nominal
FDR in all 88 cells and two macro tests. The fixed bounded-mean betting tests
in `/app/metrics.py` use familywise significance 0.01 across these 90 checks.
Passing means no detected FDR violation, not a certificate of nominal FDR.
Confidence upper bounds and repeated-seed stability are diagnostics.

The metric is zero if any adequacy test rejects, any dataset fails, output is
invalid, or the complete evaluation exceeds 6,900 seconds. Runtime has no
continuous score contribution. For detailed public-seed diagnostics, run
`/app/.venv/bin/python /app/evaluate.py --reps 8`.

## Feedback

`loop-test submit` runs the dedicated protected feedback panel and returns `official`
(the metric), `fdr_adequacy` (all checks passed), `discovery_power` (macro recall)
and `execution_ok` (completed within budget). A completed FDR rejection retains
its zero scientific score. You have ten calls, each capped at 7,140 seconds;
launched calls count even if failed, timed out or cancelled. Feedback uses
research time; collect the result in the original live session. Give any
`loop-test submit` tool call at least a 7,200-second timeout and keep its stdout
alive (`status` cannot recover a lost result, and another `submit` spends
another call). `status: running` does not guarantee source capture has
completed, so leave submitted files in `/app` unchanged until `submit` returns.
Final verification separately runs the disjoint final panel root, compares
precomputed reference results and sets the score within a 7,200-second (2-hour)
total wall, including setup and cleanup. The scientific evaluation limit also applies
within that total. This run does not use a feedback call. Nondeterministic
methods may vary between reruns. Use `loop-test --help` for other operations.

Evaluator exceptions or missing/nonfinite aggregate metrics return
`{"ok":false,"error":"evaluation_failed"}` with no scores and a nonzero exit;
a typed evaluator deadline returns `evaluation_timeout`. These calls still count.
Completed scientific zero scores and the declared candidate penalties remain
numeric feedback.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
