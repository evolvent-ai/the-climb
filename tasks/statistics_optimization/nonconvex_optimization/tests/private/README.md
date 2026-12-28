# Private evaluation artifacts

The protected build obtains release_panel_v7.json from the pinned archive and
installs it with mode 0600. The public fingerprint is in the ladder specification.
Feedback and final use separate roots derived from this protected input.
Image construction freezes 36 feedback cases in evaluation_instances_feedback.json
and 36 final cases in evaluation_instances.json. The final input digest is
part of the precomputed receipt. The loader checks the generator and realized
case hashes before candidate evaluation.
