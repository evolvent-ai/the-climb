"""FIXED public CATH parsing + the masked-residue convention.

Defines what a "chain" IS for this task. Changing it changes the evaluation
object, which is why it is in ``[files].fixed`` and restored from
``tests/_handout/`` before any scoring.

The mask convention follows ESM-IF verbatim: *"For the amino acids with masked
coordinates, we exclude the corresponding nodes from the input graph"* - i.e. a
residue missing any of N/CA/C/O is dropped, and the chain is KEPT. Measured
2026-08-14 over 150 random test chains: backbone completeness is mean 99.98% /
median 100%, and 97.3% of chains have no missing residue at all, so whole-chain
dropping would cost 2.7% for no benefit.

"Masked sequence" = the residues that survive, in chain order. Every length in
this task (design length, NSR length, the [30,500] filter) is measured on it.
"""
from __future__ import annotations

import os

BACKBONE = ("N", "CA", "C", "O")

THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F", "GLY": "G",
    "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N",
    "PRO": "P", "GLN": "Q", "ARG": "R", "SER": "S", "THR": "T", "VAL": "V",
    "TRP": "W", "TYR": "Y",
    # Common modified residues mapped to their parent (anything else is dropped).
    "MSE": "M", "SEC": "C", "PYL": "K", "HYP": "P", "SEP": "S", "TPO": "T",
    "PTR": "Y", "CSO": "C", "CME": "C", "MLY": "K", "KCX": "K", "LLP": "K",
}

MIN_LEN = 30
MAX_LEN = 500


class CathError(RuntimeError):
    """Fail-closed marker for every parse/contract failure."""


class Chain:
    """One evaluation unit: masked sequence + its backbone coordinates."""

    __slots__ = ("chain_id", "seq", "coords", "res_ids")

    def __init__(self, chain_id: str, seq: str,
                 coords: list[dict[str, tuple[float, float, float]]],
                 res_ids: list[str]) -> None:
        if not (len(seq) == len(coords) == len(res_ids)):
            raise CathError(f"{chain_id}: seq/coords/res_ids length disagree")
        self.chain_id, self.seq, self.coords, self.res_ids = chain_id, seq, coords, res_ids

    def __len__(self) -> int:
        return len(self.seq)

    def passes_length_filter(self) -> bool:
        return MIN_LEN <= len(self) <= MAX_LEN

    def write_backbone_pdb(self, path: str) -> None:
        """Write the masked backbone as a PDB for TM-score alignment.

        Residues are renumbered 1..L so the native and any ESMFold prediction of
        the designed sequence are index-aligned; USalign aligns structurally
        anyway, but contiguous numbering keeps the reference unambiguous.
        """
        one_to_three = {v: k for k, v in THREE_TO_ONE.items() if len(k) == 3}
        # Prefer the canonical 20 spellings over the modified-residue aliases.
        for three, one in (("ALA", "A"), ("CYS", "C"), ("ASP", "D"), ("GLU", "E"),
                           ("PHE", "F"), ("GLY", "G"), ("HIS", "H"), ("ILE", "I"),
                           ("LYS", "K"), ("LEU", "L"), ("MET", "M"), ("ASN", "N"),
                           ("PRO", "P"), ("GLN", "Q"), ("ARG", "R"), ("SER", "S"),
                           ("THR", "T"), ("VAL", "V"), ("TRP", "W"), ("TYR", "Y")):
            one_to_three[one] = three
        serial = 1
        lines = []
        for i, (aa, atoms) in enumerate(zip(self.seq, self.coords), start=1):
            resname = one_to_three.get(aa, "GLY")
            for atom in BACKBONE:
                x, y, z = atoms[atom]
                # Strict PDB column layout. Getting this wrong silently breaks
                # TM-score (USalign reports "Chain number 0" and every scTM
                # would fail closed):
                #   1-6 record | 7-11 serial | 13-16 name | 17 altLoc
                #   18-20 resName | 22 chainID | 23-26 resSeq | 27 iCode
                #   31-38 x | 39-46 y | 47-54 z | 55-60 occ | 61-66 bfac | 77-78 element
                # Atom names of <=3 chars are indented one column.
                lines.append(
                    f"ATOM  {serial:5d}  {atom:<3s} {resname:>3s} A{i:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          "
                    f"{atom[0]:>2s}")
                serial += 1
        lines.append("TER")
        lines.append("END")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")


def parse_chain(cif_path: str, chain_id: str) -> Chain:
    """Parse one author-named chain out of an mmCIF into a masked Chain.

    Uses gemmi (pinned in the image). Alternative conformations are collapsed to
    the first before masking so that an altloc never fabricates a gap.
    """
    import gemmi
    if not os.path.isfile(cif_path):
        raise CathError(f"structure not found: {cif_path}")
    try:
        doc = gemmi.cif.read(cif_path)
        st = gemmi.make_structure_from_block(doc.sole_block())
    except Exception as exc:  # noqa: BLE001 - any parse failure is fail-closed
        raise CathError(f"cannot parse {cif_path}: {type(exc).__name__}") from exc
    st.setup_entities()
    st.remove_alternative_conformations()
    if not len(st):
        raise CathError(f"{cif_path}: no model")

    chain = None
    for c in st[0]:
        if c.name == chain_id:
            chain = c
            break
    if chain is None:
        raise CathError(f"chain {chain_id} not in {cif_path}")

    seq, coords, res_ids = [], [], []
    for res in chain:
        one = THREE_TO_ONE.get(res.name)
        if one is None:
            continue                                   # non-standard -> masked out
        atoms = {}
        for name in BACKBONE:
            a = res.find_atom(name, "*")
            if a is None:
                break
            atoms[name] = (a.pos.x, a.pos.y, a.pos.z)
        if len(atoms) != len(BACKBONE):
            continue                                   # incomplete backbone -> masked out
        seq.append(one)
        coords.append(atoms)
        res_ids.append(str(res.seqid.num))
    if not seq:
        raise CathError(f"{cif_path}:{chain_id} has no backbone-complete residue")
    # Filenames are either "<pdb>.cif[.gz]" or the per-chain "<pdb>.<chain>.cif[.gz]";
    # the PDB id is always the first dot-separated field.
    pdb_id = os.path.basename(cif_path).split(".")[0].lower()
    return Chain(chain_id=f"{pdb_id}.{chain_id}",
                 seq="".join(seq), coords=coords, res_ids=res_ids)


def split_entry(entry: str) -> tuple[str, str]:
    """``"12as.A"`` -> ``("12as", "A")``."""
    if "." not in entry:
        raise CathError(f"malformed chain entry: {entry!r}")
    pdb, chain = entry.split(".", 1)
    if len(pdb) != 4 or not chain:
        raise CathError(f"malformed chain entry: {entry!r}")
    return pdb.lower(), chain


__all__ = ["BACKBONE", "THREE_TO_ONE", "MIN_LEN", "MAX_LEN",
           "CathError", "Chain", "parse_chain", "split_entry"]
