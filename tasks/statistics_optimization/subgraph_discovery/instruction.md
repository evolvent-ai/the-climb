# Subgraph Discovery

Develop a procedure that discovers anomalous vertex sets against unknown
background graphs. Edit `/app/candidate.py`, `/app/config.yaml`, and helper
modules; fixed public files are restored before scoring. Read
`/app/interface.py` for the callable API and `/app/search_api.py` for the
confirmation callback; `/app/contract.py` and the installed
`/app/instance_schema.json` and `/app/solution_schema.json` define field checks.

## Observations and search

An instance has `n` vertices, observed target `edges`, eight independent
background-only graphs in `background_edges`, one scalar auxiliary attribute
per vertex, `alpha = 0.10`, and `search_budget = 4`. Backgrounds include
independent-Bernoulli expected-degree and degree-corrected block models with
unknown vertex weights and block structure.

`selection_mask_seed` identifies the observed-dyad mask shared by the target and
all eight visible background graphs; `/app/problem_description.txt` specifies its
reconstruction. A zero target edge on an observed dyad is an observed absence.
Dyads outside this mask are withheld.
Search may adapt arbitrarily to these observations and the auxiliary attribute.
The total wall budget governs local computation.

## One confirmation batch

Choose the complete batch of up to four distinct supports before calling the
confirmation service, at most once per case. A second batch is rejected.
Invalid output or execution makes the entire candidate evaluation score zero,
even if other cases succeeded.

Confirmation uses complementary target dyads and eight private independent
null graphs. On each dyad it conditions on the total edges across these nine
graphs, then draws 999 exact conditional target counts. Its tie-conservative
rank p-value includes the observed count. The adjusted p-value is
`min(1, len(supports) * p_value)`, and `rejected` means this is at most alpha.
Nonempty output requires at least one rejected support in the batch. The
reported set may refine the detected support using visible-data membership
estimates. These tests control any nonempty report on global-null graphs for
a procedure fixed independently of the evaluated panel. They do not certify
vertex-level false discovery rates under alternatives.

Report exactly the vertices whose membership confidence is at least `1 - alpha`.
Confidence is a membership score, not a posterior probability or an e-value.
Runtime, truth and callback counts reported by the candidate are ignored;
the parent records actual counts.

## Evaluation and score

The primary score is the mean Jaccard overlap `|selected ∩ planted| /
|selected ∪ planted|`, first averaged within each alternative macro stratum,
then equally across the four alternative strata. Empty reports score zero on
alternatives. Recall, precision, F1, false discovery proportion, stability,
callback use and runtime are diagnostics. A minimum mean Jaccard of 0.05 and
successful execution are required for a positive score.

There are 648 cases in each of five core strata: two null backgrounds,
connected dense communities, cliques, and shifted blocks. Each covers three
structural variants and three graph scales, with three signal bands for
alternatives. Larger controls add 480 ER null graphs at n=1,000 (degrees
10 through 100) and 180 communities at n=2,000 (degrees 30/40/50, community
fractions 0.01/0.05/0.10/0.20/0.30, within/outside probability ratio 10).
The larger planted communities are sampled conditional on connectivity.

The ordinary panel has 3,900 cases. A balanced 650-case screen is a subset;
survivors complete the remaining 3,250 cases, 63 repeated-seed stability cases
and 80 public diagnostic cases. The full candidate evaluation has 4,043 cases.
All 124 scientific cells retain a 1:5 screen-to-confirmation split. ER null
controls have 48 replications per degree cell to preserve error-rate precision;
paper-community cells have 12 replications each.
Three primary null macro strata check the complete procedure's nonempty-report
rate against the fixed nominal 0.10. A valid binomial upper-tail bound for
independent heterogeneous Bernoulli observations is used in its guaranteed
crossing region, with Bonferroni across three groups. The screen/final checks
spend 0.01/0.04 probability of falsely detecting a violation. Fine family/scale
rates and simultaneous confidence bounds are also reported. Passing adequacy
is not certification that an upper confidence bound is below 0.10. Reference
results do not change the nominal threshold.

## Resources and development

Each candidate evaluation uses four CPUs. The candidate work budget is 5,100
seconds; loop-test has a 5,340-second outer limit. Final verification has a
7,200-second (2-hour) total wall for setup, all evaluations, scoring and cleanup;
each evaluation must also meet its own limit. Final runs the candidate and three
references concurrently on disjoint four-CPU allocations, for 16 CPUs and
65,536 MB of memory in total.
Failed or statistically rejected procedures may stop early.
Stop background numerical jobs before timing-sensitive loop-test calls. Background
work from the agent phase is stopped before final evaluation. A four-CPU
affinity allocation may share physical hardware with other work.

Use `python /app/evaluate.py --reps 8` for public development. Leave runnable
source and configuration in `/app` for the independent rerun.
`candidate.py` must be a regular file of at most 2,000,000 bytes.

## Feedback

`loop-test submit` evaluates current source on the same complete fixed panel,
seeds, budgets, screen, scoring, stability and public diagnostics as final,
returning aggregate `official`, `validity` and `localization`. You have ten
calls, each capped at 5,340 seconds; launched calls count even if failed,
timed out or cancelled. Feedback uses research time; collect the result in the
original live session. Final verification separately repeats candidate
evaluation, compares the frozen baseline and live references, and sets the score
within that total wall without using a feedback call. Repeated feedback uses the
same panel; statistical independence claims concern methods fixed before an
independent panel is evaluated. Use `loop-test --help` for other operations.

Evaluator exceptions or missing/nonfinite aggregate metrics return
`{"ok":false,"error":"evaluation_failed"}` with no scores and a nonzero exit;
a typed evaluator deadline returns `evaluation_timeout`. These calls still count.
Completed scientific zero scores and the declared candidate penalties remain
numeric feedback.

Your workspace has internet access.

You have 43200 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
