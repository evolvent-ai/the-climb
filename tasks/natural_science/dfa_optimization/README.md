# dfa_optimization

**Density Functional Approximation Optimization**

Design a semilocal meta-GGA exchange-correlation density functional. Submit a PySCF
evaluation kernel and assess molecular reaction energies through the fixed all-electron
self-consistent-field protocol.

Task ID: `dfa_optimization`.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

## Credits and sources

Task author: **The Climb**.

The molecular geometries and reference energy differences come from
[GSCDB137](https://github.com/JiashuLiang/GSCDB/tree/8f2c7e5f683824c79c7035714de215ec22d0f04a),
under **CC BY 4.0**. Attribution: J. Liang and
M. Head-Gordon, “Gold-Standard Chemical Database 137 (GSCDB137): A Diverse Set of
Accurate Energy Differences for Assessing and Developing Density Functionals,”
*J. Chem. Theory Comput.* **21**, 12601–12621 (2025), DOI
[10.1021/acs.jctc.5c01380](https://doi.org/10.1021/acs.jctc.5c01380).

## Data

The small XYZ/CSV pools remain in Git and are copied into the image:

| Source | Contents | Installed path |
|---|---|---|
| `environment/data/` | 63 labelled entries over 149 structures, anonymized `MOL_xxxx` / `ENTRY_xxxx` identifiers and no subset labels | `/app/data` |
| `tests/assets/hidden/` | 146 reactions over 287 structures, retaining upstream identifiers and subset labels | `/opt/task_grader/assets/hidden` |

The repack reformats XYZ headers, adds converted kcal/mol energies and anonymizes
public identifiers. Original coordinates and Hartree reference energies are
preserved.
[task.toml](task.toml) pins both pool trees.

## Software licenses

Dependencies are pinned in [environment/uv.lock](environment/uv.lock).

| Package | License |
|---|---|
| `pyscf` | Apache-2.0, with its package NOTICE |
| `gpu4pyscf-cuda12x` | Apache-2.0 |
| `gpu4pyscf-libxc-cuda12x` | GPLv3 |
| `pyscf-dispersion` | Apache-2.0 |

The bundled [libxc](https://gitlab.com/libxc/libxc) library has upstream
MPL-2.0 terms; [dftd4](https://github.com/dftd4/dftd4) and
[s-dftd3](https://github.com/dftd3/simple-dftd3) have LGPL-3.0 terms.
