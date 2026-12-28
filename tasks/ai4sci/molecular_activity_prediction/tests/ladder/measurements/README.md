# Local 55-seed measurement records

`baseline.json`, `l1.json`, `l2.json` and `l3.json` contain the 2026-10-14
from-scratch panel: 55 seeds per reference, 220 fits in total. The seeds are
numbered 5 to 59. Seeds 0 to 4 were used to select the reference methods and
their hyperparameters and are excluded from the panel, so no anchor is computed
on a seed that took part in that selection. Each record includes the captured
source-file hashes, frozen data identities, phase budgets, per-seed receipts,
seven source metrics and aggregate statistics. The corresponding
`../<rung>/meta.yaml` stores the SHA-256 of that JSON's exact bytes as
`score.signature_sha256`.

| Reference | Mean R² | Sample SD | Lowest seed | Highest seed |
|---|---:|---:|---:|---:|
| baseline | −0.07786270441363174 | 0 | −0.077863 | −0.077863 |
| L1 | 0.3075177960248237 | 0.010858580 | 0.281270 | 0.330937 |
| L2 | 0.38450506224531567 | 0.010286606 | 0.364551 | 0.411357 |
| L3 | 0.4746788853836626 | 0.011597818 | 0.447938 | 0.503039 |

All 55 matched seeds improve at both adjacent learned rungs. The mean paired
gains are 0.076987 for L2 over L1 and 0.090174 for L3 over L2. Exact paired
differences are in [paired_comparisons.json](../paired_comparisons.json).
No single seed of a lower rung reaches the next rung's anchor minus the 0.030
tie tolerance, and every seed clears its own rung at that tolerance.
The [reference notes](../../../solution/reference.md) describe the methods,
data protocol and interpretation of these scores.

These measurements used fresh locked CPU environments and explicit native
processes on an x86_64 Linux host with 32 CPU cores. No rung uses a GPU. They
carry `execution: author_local_native_no_jail` and
`runtime_acceptance: pending`. Historical absolute paths inside receipts
identify the original execution artifacts; they are not runtime dependencies.
The repository does not include model checkpoints, feature caches or run logs.

The shipped measurement JSON bytes and their historical acceptance fields are
preserved unchanged. Current metadata links separate supported-runtime
qualification evidence: three fresh complete re-executions per reference at
existing seeds 5, 6 and 7.
These re-executions add no seeds to the 55-seed panel. The [reference notes](../../../solution/reference.md)
bind current readiness reporting to the observed image. The verifier continues to use the validated signed values as
ladder anchors; unsigned or inconsistent records cannot yield a ladder reward.

L3 was selected using the same test, as disclosed in
[selection.json](../selection.json). That compact historical summary is
provenance, not a reward-bearing measurement. This panel confirms fixed recipe
reproducibility on seeds that took no part in selection; it is not an untouched
confirmation experiment, because the test rows are the same ones the selection
used.
