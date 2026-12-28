# Private release panel

The official `release_panel_v6.json` is deliberately absent from Git. A release
maintainer provisions it once, backs the complete JSON record up in the
benchmark secret store, and injects that same record into every image for panel
version `frontierstats-model-x-cit-l1-final-v6`.

The record contains one 256-bit root. The grader derives five fixed block seeds,
one ordering seed, and all case-level randomness through domain-separated HMAC.
Only the one-way panel fingerprint is public. The root, derived seeds, truth,
and pair identities never enter `/app` or agent-visible logs.

Provision a new root only after incrementing the panel version:

```bash
python solution/provision_release_panel.py --acknowledge-new-panel-version
```

The official image build restores the exact private JSON through the pinned
`tests/ladder/evidence_manifest.json` and the canonical `climb build-image`
staging path. The five private audit roots are retained separately for release
qualification; their public commitments are in `solution/audit_roots_v6.json`.
A source-only checkout cannot build an official scoring image without the
maintainer-owned final-panel artifact. Version 5 commitments remain preserved
in the reference-evidence archive; no version 5 root preimage was recovered.
