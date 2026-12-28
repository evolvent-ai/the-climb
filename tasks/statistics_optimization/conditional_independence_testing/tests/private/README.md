# Private release panel

The current `release_panel_v10.json` is deliberately absent from Git. Its declared
version is `frontierstats-cit-v5-final-v2`, suite `frontierstats-cit-v5`. A release
maintainer backs the complete JSON record up in the benchmark secret store and
injects that same record into every image for this panel version.

The record contains one 256-bit root. The grader derives five fixed block seeds,
one ordering seed, and case-level randomness through domain-separated HMAC.
Only the one-way panel fingerprint is public. Raw roots, derived seeds, truth,
and pair identities never enter `/app` or agent-visible logs.

The publishing workflow uses the `task-image-build` environment secret
`TASK_FRONTIERSTATS_CIT_FINAL_PANEL_V6` and restores
this exact versioned filename. The five independent audit roots use
`TASK_FRONTIERSTATS_CIT_AUDIT_ROOTS_V11`; their public commitment is
`solution/audit_roots_v11.json`. A source-only checkout cannot build an official
scoring image without the maintainer-owned final artifact.

Creating new roots defines a new benchmark version. It is not a way to repair
an unsuccessful statistical result. Keep both private artifacts outside Git,
with directory mode 0700 and file mode 0600. The loader rejects any mismatch
between the private record and the fingerprint declared in `final_panel.py`.
