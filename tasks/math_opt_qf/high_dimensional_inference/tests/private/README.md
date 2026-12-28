# Private evaluation artifacts

The new panel is `frontierstats-hdci-research-heavy-mar-v4-nominal-v5` in
`release_panel_private_v5.json`. Its root remains outside Git, with mode 0600 in
a grader-owned directory. Loop-test and final load the same panel and derive the
same candidate inputs and seeds. Ladder anchors use this scored panel.

The prior `release_panel_private_v4.json` remains historical evidence.
`hidden_generator_v4.py` must match the current `../production_generator.py`
and `hidden_generator_v4.sha256`. The Dockerfile installs that exact source copy
and writes its SHA256 sidecar before validating the private bundle. Independent
reference calibration uses a separate root and froze both `../calibration/reference_bounds.json` and
`reference_widths_v4.json` with its SHA256 file. All 288 width cells must be
measured and bound to the generator before scoring is enabled. The historical
coverage bounds retain calibration provenance and do not relax the v5 nominal
adequacy tests. Official sample allocation is in `../final_panel.py`.

`reference_generator_installation.json` binds the exact current generator
bytes to the original calibrated source after the environment-variable and
feedback-function names changed. The width and bound records retain their
original bytes and source hashes. The reader rejects any unbound source change.
The existing protocol binding includes this file with the other private
reference records.

Rebuild and pin the image after changing the panel, generator or calibration.
Historical panels and anchors cannot validate this version. See
[task overview](../../README.md) for counts and provenance.
