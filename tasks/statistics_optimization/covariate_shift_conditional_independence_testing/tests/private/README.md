# Private release panel

The official `release_panel_v4.json` is deliberately absent from Git. A release
maintainer provisions it once, backs the complete JSON record up in the
benchmark secret store, and injects that same record into every image for panel
version `frontierstats-covariate-shift-cit-l2-final-v4`.

The record contains one 256-bit root. The grader derives five fixed block seeds,
one ordering seed, and all case-level randomness through domain-separated HMAC.
Only the one-way panel fingerprint is public. The root, derived seeds, truth,
and pair identities never enter `/app` or agent-visible logs.

From the repository root, provision a new root only after incrementing the panel version:

```bash
python scripts/covariate_shift_conditional_independence_testing/provision_release_panel.py --acknowledge-new-panel-version
```

The official image build restores the backed-up JSON from the repository secret
`TASK_FRONTIERSTATS_COVARIATE_SHIFT_CIT_L2_FINAL_PANEL_V1` (the legacy physical
slot now holding final-v4). A source-only checkout cannot build an
official scoring image without that maintainer-owned artifact.
