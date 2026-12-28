# Density-functional energy-difference training set

This release contains labeled energy-difference entries for developing a constrained meta-GGA density-functional approximation. `entries.csv` is the complete training set; no validation split is supplied. Each entry gives its scientific data type, the linear energy-difference expression, and its reference value.

`molecules.csv` lists the anonymous structures used by the entries. The corresponding XYZ file gives Cartesian geometry, charge, multiplicity, and the basis to use. XYZ Cartesian coordinates are in **angstrom (Å)**. `MOL_xxxx` and `ENTRY_xxxx` are opaque task identifiers; do not infer chemical provenance from them.

## PySCF spin convention

This task uses PySCF. The `multiplicity_2S_plus_1` value in `molecules.csv` and the `multiplicity=` value in each XYZ comment are the conventional spin multiplicity **2S+1**. They must **not** be passed directly to `mol.spin`. Set `mol.spin` to the separate `pyscf_spin_2S` value, namely **2S = multiplicity - 1** (equivalently `N_alpha - N_beta`). For example: singlet multiplicity 1 -> `mol.spin = 0`; doublet 2 -> 1; triplet 3 -> 2.

Use the convention `Delta E = sum_i c_i E(MOL_i)`, where `c_i` is the signed integer shown in `energy_expression`. Reference energies are provided in Hartree and kcal mol^-1. Data-type codes are: BH = barrier height; IS = isomerization energy; NC = noncovalent interaction energy; TC = thermochemistry; TM = transition-metal energy.

The requested basis must be used as written for every molecule. All structures are independent single-point calculations; no geometry optimization is part of this task.
