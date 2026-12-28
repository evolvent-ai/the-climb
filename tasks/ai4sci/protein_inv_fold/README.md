# protein_inv_fold

**Protein Inverse Folding**

Train an inverse-folding model from scratch to design amino-acid sequences for supplied
protein backbones. Evaluate the sequences by native sequence recovery and predicted
structural self-consistency.

Task ID: `protein_inv_fold`.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

The image supplies CATH training/validation files and keeps primary/date evaluation
pools private. Release builds retrieve exact accepted-image data from immutable,
byte-checked HF archives; the original data receipt is preserved separately from
new delivery verification. ESMFold uses its existing immutable HF revision and
remains grader-private.
