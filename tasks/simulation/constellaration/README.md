# constellaration

**ConStellaration**

Design feasible stellarator plasma boundaries for the ConStellaration P2 and P3
benchmarks. Optimize the prescribed engineering and plasma-physics objectives under the
fixed evaluation budget.

Task ID: `constellaration`.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

## Sources and licenses

The [ConStellaration source](https://github.com/proximafusion/constellaration)
is pinned to `112b20ae07193910d467d26033fe51022e641b9f` (MIT). The complete
upstream license and Proxima Fusion copyright notice remain read-only at
`/opt/constellaration-src/LICENSE`.

The [research dataset](https://huggingface.co/datasets/proxima-fusion/constellaration)
is pinned to `8da71572eb63ce93e77ce89bec0d7c30b7eba89e`. Its original card
declares MIT, credits Proxima Fusion and lists Alexander Bauer and Santiago A.
Cadena as authors; see [the paper](https://arxiv.org/abs/2506.19583). The card
is preserved verbatim at `/data/constellaration/README.md`. The pinned dataset
tree has no separate `LICENSE`, `COPYING` or `NOTICE` file.

Public leaderboard coefficient payloads remain external to the image.
Reference materializers fetch pinned HTTPS rows from
`constellaration-bench-results` and `constellaration-bench-submissions` and
verify byte lengths and SHA-256 values. The audited revisions did not establish
an off-platform redistribution grant.
