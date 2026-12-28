"""Trusted scoring library for protein_inv_fold.

Shared metric definitions and folding protocol for three consumers:

  * ``/app/score_local.py``      - the agent's unmetered local self-check
  * ``tests/loop_test_cli.py``      - the coarse mid-run feedback channel
  * ``tests/pipeline/step_3_scorer.py`` - the authoritative final score

The public evaluator requests folds through the sequence-only service. The
grader loads this pristine metric and direct folding implementation by absolute
path. An edited /app copy cannot move the authoritative score; model weights
remain in the private grader tree.

Metric (see instruction.md):

    NSR       = per-residue identity vs the native sequence, mean over the N
                submitted designs, then mean over chains.
    scTM      = fold each design with ESMFold, TM-score against the native
                backbone, take best-of-N per chain, then mean over chains.
    composite = (NSR + scTM) / 2                      # both in [0, 1]

Higher is better. scRMSD is reported for diagnostics only and never enters the
composite.

Determinism caveat (documented, not hidden): batched ESMFold inference on GPU is
not bit-wise reproducible - batch composition and cuDNN algorithm selection
perturb the last digits and recycling amplifies it. scTM is reproducible to a
tolerance, which ``tie_tolerance`` must cover. NSR is exact.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = frozenset(STANDARD_AA)

# Filled by the grader/Dockerfile; overridable for local runs.
USALIGN_BIN = os.environ.get("TASK_USALIGN_BIN", "/usr/local/bin/USalign")
ESMFOLD_DIR = os.environ.get("TASK_ESMFOLD_DIR", "/opt/task_grader/models/esmfold_v1")


class ScoringError(RuntimeError):
    """Fail-closed marker: every malformed input path raises this."""


# --------------------------------------------------------------------------
# NSR - exact, pure-python, no dependencies
# --------------------------------------------------------------------------

def sequence_recovery(design: str, native: str) -> float:
    """Per-residue identity in [0, 1].

    Both strings are the *masked* sequence: only residues with a complete
    N/CA/C/O backbone are present, in chain order (see lib/cath.py). Length
    mismatch is a contract violation, not a scoring event.
    """
    if len(design) != len(native):
        raise ScoringError(
            f"design length {len(design)} != native length {len(native)}")
    if not native:
        raise ScoringError("empty native sequence")
    hits = sum(1 for a, b in zip(design, native) if a == b)
    return hits / len(native)


def chain_nsr(designs: list[str], native: str) -> float:
    """Mean recovery over the N designs for one chain."""
    if not designs:
        raise ScoringError("no designs for chain")
    return sum(sequence_recovery(d, native) for d in designs) / len(designs)


# --------------------------------------------------------------------------
# scTM - ESMFold refold + TM-score against the native backbone
# --------------------------------------------------------------------------

def tm_score(pred_pdb: str, native_pdb: str, *, usalign: str | None = None) -> tuple[float, float]:
    """(TM-score, RMSD) of ``pred_pdb`` onto ``native_pdb``.

    TM-score is normalised by the *native* (reference) length, which is what
    self-consistency means here: how well the designed sequence refolds to the
    given backbone. USalign is pinned in the image; a missing binary is a
    fail-closed error, never a silent zero.
    """
    binary = usalign or USALIGN_BIN
    if not (os.path.isfile(binary) and os.access(binary, os.X_OK)):
        raise ScoringError(f"USalign binary not executable at {binary}")
    proc = subprocess.run(
        # -ter 0: whole chain. Normalisation is reported per-structure; we read
        # the line normalised by the SECOND structure (the native reference).
        [binary, pred_pdb, native_pdb, "-ter", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300,
    )
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-300:]
        raise ScoringError(f"USalign exit {proc.returncode}: {tail}")
    tm, rmsd = None, None
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        s = line.strip()
        if s.startswith("TM-score=") and "Structure_2" in s:
            tm = float(s.split("=")[1].split()[0])
        elif rmsd is None and "RMSD=" in s:
            try:
                rmsd = float(s.split("RMSD=")[1].split(",")[0])
            except (IndexError, ValueError):
                pass
    if tm is None:
        raise ScoringError("USalign produced no Structure_2-normalised TM-score")
    return tm, (rmsd if rmsd is not None else float("nan"))


def chain_sctm(pred_pdbs: list[str], native_pdb: str) -> tuple[float, float]:
    """best-of-N scTM for one chain, plus the scRMSD of the winning design."""
    if not pred_pdbs:
        raise ScoringError("no predicted structures for chain")
    best_tm, best_rmsd = -1.0, float("nan")
    for p in pred_pdbs:
        tm, rmsd = tm_score(p, native_pdb)
        if tm > best_tm:
            best_tm, best_rmsd = tm, rmsd
    return best_tm, best_rmsd


# --------------------------------------------------------------------------
# Composite
# --------------------------------------------------------------------------

def composite(nsr: float, sctm: float) -> float:
    """Headline metric: the equal-weight arithmetic mean, both parts in [0,1].

    Task-specific aggregation - no paper reports this mean. instruction.md
    states the graded quantity; the deviation from paper convention is that
    NSR is a MEAN over the designs while scTM is a MAX over them.
    """
    for name, v in (("nsr", nsr), ("sctm", sctm)):
        if not (0.0 - 1e-9 <= v <= 1.0 + 1e-9):
            raise ScoringError(f"{name} out of [0,1]: {v}")
    return (nsr + sctm) / 2.0


@dataclass
class ChainScore:
    chain_id: str
    nsr: float
    sctm: float
    scrmsd: float = float("nan")
    composite: float = 0.0

    def __post_init__(self) -> None:
        self.composite = composite(self.nsr, self.sctm)


@dataclass
class PoolScore:
    """Aggregate over a chain pool. Means are taken per chain, unweighted."""
    chains: list[ChainScore] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.chains)

    @property
    def nsr(self) -> float:
        return sum(c.nsr for c in self.chains) / self.n if self.n else 0.0

    @property
    def sctm(self) -> float:
        return sum(c.sctm for c in self.chains) / self.n if self.n else 0.0

    @property
    def composite(self) -> float:
        return composite(self.nsr, self.sctm) if self.n else 0.0

    def as_dict(self) -> dict:
        return {"n_chains": self.n, "nsr": self.nsr,
                "sctm": self.sctm, "composite": self.composite}


# --------------------------------------------------------------------------
# Submission shape gate - structure only; the grader recomputes every number
# --------------------------------------------------------------------------

def validate_designs(designs: dict, expected: dict[str, int], n_seqs: int) -> None:
    """Fail closed unless the submission matches the declared contract exactly.

    ``expected`` maps chain_id -> masked native length. Checked: chain set is
    identical (no missing, no extra), exactly ``n_seqs`` designs per chain,
    every design matches the masked length, alphabet is the 20 standard amino
    acids. Anything else raises.
    """
    if not isinstance(designs, dict):
        raise ScoringError("designs must be a JSON object")
    got, want = set(designs), set(expected)
    if got != want:
        missing, extra = sorted(want - got)[:5], sorted(got - want)[:5]
        raise ScoringError(f"chain set mismatch (missing={missing} extra={extra})")
    for cid, seqs in designs.items():
        if not isinstance(seqs, list):
            raise ScoringError(f"{cid}: designs must be a list")
        if len(seqs) != n_seqs:
            raise ScoringError(f"{cid}: expected {n_seqs} designs, got {len(seqs)}")
        for i, s in enumerate(seqs):
            if not isinstance(s, str):
                raise ScoringError(f"{cid}[{i}]: design must be a string")
            if len(s) != expected[cid]:
                raise ScoringError(
                    f"{cid}[{i}]: length {len(s)} != masked native length {expected[cid]}")
            bad = set(s) - AA_SET
            if bad:
                raise ScoringError(
                    f"{cid}[{i}]: non-standard residues {sorted(bad)[:5]}")


# --------------------------------------------------------------------------
# Folding - the only part that needs a GPU
# --------------------------------------------------------------------------

def _load_esmfold(device: str = "cuda"):
    """Load the pinned ESMFold. Import is local so that NSR-only paths (and the
    gate's static checks) never pay the torch import cost."""
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding
    tok = AutoTokenizer.from_pretrained(ESMFOLD_DIR, local_files_only=True)
    model = EsmForProteinFolding.from_pretrained(
        ESMFOLD_DIR, low_cpu_mem_usage=True, local_files_only=True)
    model = model.to(device).eval()
    model.esm = model.esm.half()
    # The task's large-memory GPUs can evaluate triangle attention without the
    # Python chunk loop. At batch=8, a 37..489-residue paired screen produced
    # byte-identical PDBs for all 192 designs and used 45 GiB of live tensors
    # (58 GiB reserved). Leave headroom for the 500-residue admission limit;
    # smaller or occupied GPUs retain the original memory-saving policy.
    chunk = 64
    if torch.device(device).type == "cuda":
        free, _total = torch.cuda.mem_get_info(device)
        if free >= 64 * 1024**3:
            chunk = None
    model.trunk.set_chunk_size(chunk)
    return tok, model


def fold_sequences(seqs: list[str], out_dir: str, *, device: str = "cuda",
                   bucket_tolerance: int = 32, max_batch: int = 8,
                   _loaded=None) -> list[str]:
    """Fold ``seqs`` with ESMFold, write PDBs, return their paths in order.

    LENGTH BUCKETING IS LOAD-BEARING, not an optimisation. Measured 2026-08-14
    on L20X: same-length batching gives 3.24x at L=128 and 1.60x at L=192, while
    batching mixed lengths padded to maxlen=232 gave 1.12 -> 1.14 folds/s, i.e.
    nothing - padding short chains to the longest eats the entire benefit. So we
    group by length before batching.
    """
    import torch
    os.makedirs(out_dir, exist_ok=True)
    tok, model = _loaded if _loaded is not None else _load_esmfold(device)

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    paths: list[str | None] = [None] * len(seqs)
    batch: list[int] = []

    def flush(idxs: list[int]) -> None:
        if not idxs:
            return
        enc = tok([seqs[i] for i in idxs], return_tensors="pt",
                  padding=True, add_special_tokens=False)
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            out = model(ids, attention_mask=mask)
        pdbs = model.output_to_pdb(out)
        for j, i in enumerate(idxs):
            p = os.path.join(out_dir, f"design_{i:06d}.pdb")
            with open(p, "w") as f:
                f.write(pdbs[j])
            paths[i] = p

    for i in order:
        if batch and (len(seqs[i]) - len(seqs[batch[0]]) > bucket_tolerance
                      or len(batch) >= max_batch):
            flush(batch)
            batch = []
        batch.append(i)
    flush(batch)

    if any(p is None for p in paths):
        raise ScoringError("ESMFold did not produce a structure for every design")
    return [p for p in paths if p is not None]


def score_pool(designs: dict, natives: dict, native_pdb_dir: str, *,
               n_seqs: int, device: str = "cuda",
               scratch: str | None = None) -> PoolScore:
    """The one authoritative path: shape gate -> NSR -> fold -> scTM -> composite.

    ``natives`` maps chain_id -> masked native sequence; ``native_pdb_dir`` holds
    ``<chain_id>.pdb`` backbones written by lib/cath.py under the same mask.
    loop_test and the final verifier both call exactly this function.
    """
    validate_designs(designs, {c: len(s) for c, s in natives.items()}, n_seqs)

    own = scratch is None
    scratch = scratch or tempfile.mkdtemp(prefix="task_pif_fold_")
    try:
        flat: list[str] = []
        spans: dict[str, tuple[int, int]] = {}
        for cid in sorted(designs):
            start = len(flat)
            flat.extend(designs[cid])
            spans[cid] = (start, len(flat))

        loaded = _load_esmfold(device)
        pdbs = fold_sequences(flat, scratch, device=device, _loaded=loaded)

        def score_chain(cid: str) -> ChainScore:
            lo, hi = spans[cid]
            native_pdb = os.path.join(native_pdb_dir, f"{cid}.pdb")
            if not os.path.isfile(native_pdb):
                raise ScoringError(f"missing native backbone for {cid}")
            sctm, scrmsd = chain_sctm(pdbs[lo:hi], native_pdb)
            return ChainScore(
                chain_id=cid,
                nsr=chain_nsr(designs[cid], natives[cid]),
                sctm=sctm, scrmsd=scrmsd)

        # USalign is a separate, single-threaded CPU process. With two scoring
        # shards, at most 16 workers each fit the task's 32-CPU allocation.
        # Keep each chain's design order (including ties) and the pool's sorted
        # reduction order unchanged. map propagates any failed alignment; a
        # partially scored pool must never become a plausible-looking reward.
        workers = min(16, os.cpu_count() or 1, max(1, len(designs)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            chains = list(executor.map(score_chain, sorted(designs)))
        return PoolScore(chains=chains)
    finally:
        if own:
            shutil.rmtree(scratch, ignore_errors=True)


__all__ = [
    "STANDARD_AA", "AA_SET", "ScoringError",
    "sequence_recovery", "chain_nsr", "tm_score", "chain_sctm",
    "composite", "ChainScore", "PoolScore",
    "validate_designs", "fold_sequences", "score_pool",
]
