# molecular_activity_prediction: reference methods

The recorded baseline and L1–L3 each retain **55 fresh CPU training seeds** (5–59)
from local author measurements. Supported-runtime qualification re-executed each
frozen reference three times at previously measured seeds 5, 6 and 7: 12 complete
CPU runs in total. The original 55-seed panel, exact measurement bytes and anchors
remain unchanged.

Current eligibility reports qualification of the observed image pinned in
[task.toml](../task.toml). Each rung's `evidence.records` links immutable private
qualification reviews that identify the image and underlying execution records.
Publication status does not alter numerical scoring against the recorded anchors.

L1 adapts LANTERN's Morgan-only Random Forest: radius-2 chiral Morgan counts,
2,048 dimensions, train-fitted scaling and 100 trees. The upstream positional
fingerprint argument is corrected; this is the paper's weaker Morgan-only setting.
Its stronger RF setting ties L2 under this task's tolerance, so the ladder's
chosen comparison must not be described as the paper's best setting.

L2 adapts Bensaada's single-author ChemRxiv preprint, using 2,048 ECFP4 bits and
MolWt, rotatable-bond count, TPSA and MolLogP. It is a human method reference,
not a claim of independent state-of-the-art status. L3 concatenates ECFP4,
atom-pair counts, topological-torsion counts, 210 RDKit descriptors and 250
NetLSD cosine trace features, totaling 4,556 inputs. Both use one CPU XGBoost
model, 500 trees and train-only imputation/target scaling, with the terminal tree
and no validation checkpoint selection. L4 is the bound R² ≤ 1 per nonconstant
source and therefore for their equal-weight mean.

Configuration selection observed the fixed 667-example test: a 25-configuration
seed-0 screen, then seeds 1–4 for shortlisted candidates. The subsequent fixed
55-seed refit demonstrates reproducibility; it is not an untouched confirmation
set. Source-disjoint train/test molecules do not remove that selection history.

Each selected implementation has a `reference_source.json` installed-source
manifest. Historical record source hashes remain in `spec.json.frozen_references`;
current installation hashes are separate in `installed_references`. The preserved
LANTERN license notice is included in the frozen data payload. Build-time data
retrieval uses the task's pinned HF manifest.

The canonical ladder files preserve exact values, source identities and signatures:

- [BASELINE metadata](../tests/ladder/baseline/meta.yaml): Mean of the harmonized training target.
- [L1 metadata](../tests/ladder/l1/meta.yaml): Morgan counts + 100-tree Random Forest. [10.1038/s44488-026-00007-x](https://doi.org/10.1038/s44488-026-00007-x) [Upstream source](https://github.com/AsalMehradfar/LANTERN).
- [L2 metadata](../tests/ladder/l2/meta.yaml): ECFP4 + four descriptors + XGBoost. [10.26434/chemrxiv.15007788/v1](https://doi.org/10.26434/chemrxiv.15007788/v1) [Upstream source](https://github.com/Hich00b/lnp-transfection-ml).
- [L3 metadata](../tests/ladder/l3/meta.yaml): ECFP4 + atom-pair/torsion counts + RDKit descriptors + NetLSD cosine + XGBoost.
- [L4 metadata](../tests/ladder/l4/meta.yaml): L4.

Selected reference implementations remain under `solution/`; `solve.sh` installs
the declared reference into the task image. Retained upstream notices and bundled
licenses continue to apply. Build and replay use the fixed task environment.
