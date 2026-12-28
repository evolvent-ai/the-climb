#!/usr/bin/env python3
"""Build the PDB DATE-SPLIT out-of-distribution test set for protein_inv_fold.

WHY THIS EXISTS
---------------
The primary test pool is the ESM-IF CATH 4.3 topology split. That split is
topology-deduplicated but NOT chain-sequence-deduplicated, and it leaks:
33/1882 test chains share an exact 20-mer with a training chain and five are
100 %-coverage duplicates (spec.json held_out.note). The date-split pool uses
later depositions together with sequence-level redundancy and training-homology
filters. Remote or partial homologues can remain; the limitations are described
in solution/reference.md, Data and reproducibility.

PROTOCOL PROVENANCE
-------------------
Deposition-date splitting follows Campbell et al., "Generative Flows on
Discrete State-Spaces" (MultiFlow, ICML 2024) and the inverse-folding work that
adopted it. Structure parsing, masking and redundancy removal follow
ProteinMPNN (Dauparas et al., Science 2022) and, inside this task, the FIXED
admission rules in environment/lib/cath.py -- the same code the scorer uses, so
a chain admitted here is admitted identically at scoring time.

The construction is reproducible from this script, but the OUTPUT IS FROZEN:
the evaluator reads the committed chain list and never re-queries the PDB.
Re-running this script months later would return more structures (the PDB
grows) and a different sample.

THE THREE THINGS THAT MUST BE PINNED, AND ARE
---------------------------------------------
(a) CUTOFF_DATE     -- 2020-01-01
(b) every filter + both redundancy thresholds -- see the constants below
(c) SAMPLE_SEED / TARGET_N -- 0 / 1000

CUTOFF derivation (measured 2026-08-27, not guessed): the deposition dates of
all 17,339 unique PDB entries behind the 18,226 train+val chains were pulled
from the RCSB data API; 17,331 resolved and the LATEST is 2019-05-15.
2020-01-01 clears that by 7.5 months, which also covers the 8 entries whose
dates could not be resolved. There is no distillation data in this task -- the
rungs train on the CATH train split only -- so train+val is the complete
training corpus.

    python environment/build_data/prep_datesplit.py --out /build/datesplit --workers 32
    python environment/build_data/prep_datesplit.py --out /tmp/dsmoke --target 20 --workers 16
    python environment/build_data/prep_datesplit.py --out /build/datesplit \\
        --replay tests/ladder/datesplit_frozen.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
from pathlib import Path
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import http.client
import urllib.error
import urllib.request

# --- (a) DATE BOUNDARY ------------------------------------------------------
CUTOFF_DATE = "2020-01-01"          # strictly after max train deposit 2019-05-15
TRAIN_MAX_DEPOSIT = "2019-05-15"    # measured; recorded so the margin is auditable

# --- (b) FILTERS AND REDUNDANCY THRESHOLDS ----------------------------------
EXPTL_METHOD = "X-RAY DIFFRACTION"
RESOLUTION_MAX = 2.5
POLYMER_LEN_MIN, POLYMER_LEN_MAX = 30, 500   # matches lib.cath MIN_LEN/MAX_LEN
SINGLE_CHAIN_ONLY = True                     # exactly one deposited polymer instance
MASKED_FRACTION_MIN = 0.90   # >=90% of modelled residues survive lib.cath masking,
                             # i.e. reject chains that are mostly non-standard/UNK
CLUSTER_MIN_SEQ_ID = 0.30    # within-set MMseqs2 clustering
CLUSTER_MIN_COV = 0.50
TRAIN_MIN_SEQ_ID = 0.30      # drop candidates >=30% identity to ANY train/val chain
TRAIN_MIN_COV = 0.50
TRAIN_EVALUE = 1e-3
# Bidirectional coverage (cov-mode 0) alone MISSES local/domain-level homology:
# on the first clean build 3/449 survivors still reached 0.384 identity and
# shared exact 20-mers with training chains, because a short test chain matching
# only part of a long training chain fails the 50% target-coverage test. Both
# extra rules below close that hole, and the k-mer rule is the SAME yardstick
# used to audit the CATH split (spec.json held_out.note).
TRAIN_COV_MODES = (0, 2)     # 2 = coverage of query only
TRAIN_KMER = 20              # drop candidates sharing ANY exact 20-mer with train

# --- (c) SAMPLE ------------------------------------------------------------
TARGET_N = 1000
# 449 (the literature-conventional size for this kind of set) was the FIRST
# build and it was a self-imposed cap, not a supply limit: the same thresholds
# yield 1,225 candidates and 1,101 admitted-and-deduplicated chains. Owner
# raised it to 1,000 on 2026-08-27 to buy statistical power - the paired
# bootstrap CI half-width on a rung-to-rung delta goes from +-0.0035 at n=449
# to +-0.0022 at n~1,100, which is what a ~0.006 effect needs to be resolvable.
# NOTHING was relaxed to get there: the within-set 30% clustering, the
# three-rule train-homology filter and the single-chain requirement all stand.
SAMPLE_SEED = 0
BUFFER_MULT = 2.5            # download this multiple of TARGET_N before admitting
                             # (capped by the candidate pool, which is smaller)

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
RCSB_CIF = "https://files.rcsb.org/download/{pdb}.cif.gz"

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
from lib import cath  # noqa: E402  the FIXED admission rules


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _post(url: str, payload: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# ---------------------------------------------------------------------------
# stage 1: query RCSB for everything deposited after the cutoff that passes the
# structural filters. Entity-level so the length filter is the polymer's own.
# ---------------------------------------------------------------------------

def rcsb_query(work: str) -> list[str]:
    cache = os.path.join(work, "candidates_raw.json")
    if os.path.isfile(cache):
        return json.load(open(cache))
    nodes = [
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "exptl.method", "operator": "exact_match",
            "value": EXPTL_METHOD}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entry_info.resolution_combined",
            "operator": "less_or_equal", "value": RESOLUTION_MAX}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_accession_info.deposit_date",
            "operator": "greater_or_equal", "value": CUTOFF_DATE}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "entity_poly.rcsb_sample_sequence_length",
            "operator": "range",
            "value": {"from": POLYMER_LEN_MIN, "to": POLYMER_LEN_MAX}}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "entity_poly.rcsb_entity_polymer_type",
            "operator": "exact_match", "value": "Protein"}},
    ]
    if SINGLE_CHAIN_ONLY:
        nodes += [
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_entry_info.deposited_polymer_entity_instance_count",
                "operator": "equals", "value": 1}},
            {"type": "terminal", "service": "text", "parameters": {
                "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                "operator": "equals", "value": 1}},
        ]
    ids, start, rows = [], 0, 1000
    while True:
        q = {"query": {"type": "group", "logical_operator": "and", "nodes": nodes},
             "return_type": "polymer_entity",
             "request_options": {"paginate": {"start": start, "rows": rows},
                                 "results_content_type": ["experimental"],
                                 "sort": [{"sort_by": "rcsb_entry_container_identifiers.entry_id",
                                           "direction": "asc"}]}}
        d = _post(SEARCH_URL, q)
        total = d["total_count"]
        ids += [r["identifier"] for r in d["result_set"]]
        print(f"[query] {len(ids)}/{total}", flush=True)
        start += rows
        if start >= total:
            break
    ids = sorted(set(ids))
    json.dump(ids, open(cache, "w"))
    return ids


def entity_metadata(entity_ids: list[str], work: str) -> dict:
    """auth chain id + canonical sequence + deposit date per entity."""
    cache = os.path.join(work, "candidates_meta.json")
    if os.path.isfile(cache):
        return json.load(open(cache))
    meta, B = {}, 200
    for i in range(0, len(entity_ids), B):
        chunk = entity_ids[i:i + B]
        ql = ("{polymer_entities(entity_ids:%s){rcsb_id "
              "entity_poly{pdbx_seq_one_letter_code_can} "
              "rcsb_polymer_entity_container_identifiers{auth_asym_ids} "
              "entry{rcsb_accession_info{deposit_date} "
              "rcsb_entry_info{resolution_combined}}}}" % json.dumps(chunk))
        for attempt in range(3):
            try:
                d = _post(GRAPHQL_URL, {"query": ql})
                for e in d["data"]["polymer_entities"] or []:
                    if not e:
                        continue
                    ids_ = (e.get("rcsb_polymer_entity_container_identifiers")
                            or {}).get("auth_asym_ids") or []
                    seq = (e.get("entity_poly") or {}).get(
                        "pdbx_seq_one_letter_code_can") or ""
                    entry = e.get("entry") or {}
                    res = (entry.get("rcsb_entry_info") or {}).get("resolution_combined")
                    if not ids_ or not seq:
                        continue
                    pdb = e["rcsb_id"].split("_")[0].lower()
                    meta[e["rcsb_id"]] = {
                        "pdb": pdb, "chain": sorted(ids_)[0],
                        "seq": seq.replace("\n", "").upper(),
                        "deposit_date": ((entry.get("rcsb_accession_info") or {})
                                         .get("deposit_date") or "")[:10],
                        "resolution": (res[0] if isinstance(res, list) and res else res),
                    }
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    print(f"[meta] batch {i} failed: {exc}", flush=True)
                time.sleep(2)
        if (i // B) % 10 == 0:
            print(f"[meta] {i + B}/{len(entity_ids)} got={len(meta)}", flush=True)
    json.dump(meta, open(cache, "w"))
    return meta


# ---------------------------------------------------------------------------
# stage 2: redundancy removal (MMseqs2)
# ---------------------------------------------------------------------------

def write_fasta(path: str, seqs: dict[str, str]) -> str:
    with open(path, "w") as f:
        for k, v in sorted(seqs.items()):
            f.write(f">{k}\n{v}\n")
    return path


def mmseqs_cluster(mmseqs: str, seqs: dict[str, str], work: str,
                   tag: str) -> list[str]:
    """Return one representative per cluster at CLUSTER_MIN_SEQ_ID."""
    d = os.path.join(work, f"clu_{tag}")
    os.makedirs(d, exist_ok=True)
    fa = write_fasta(os.path.join(d, "in.fasta"), seqs)
    pref = os.path.join(d, "res")
    subprocess.run([mmseqs, "easy-cluster", fa, pref, os.path.join(d, "tmp"),
                    "--min-seq-id", str(CLUSTER_MIN_SEQ_ID),
                    "-c", str(CLUSTER_MIN_COV), "--cov-mode", "0",
                    "-v", "1"], check=True)
    reps = []
    with open(pref + "_rep_seq.fasta") as f:
        for line in f:
            if line.startswith(">"):
                reps.append(line[1:].strip().split()[0])
    return sorted(set(reps))


def mmseqs_vs_train(mmseqs: str, seqs: dict[str, str], train_fasta: str,
                    work: str, tag: str) -> set[str]:
    """Candidate ids homologous to ANY train/val chain, by three rules:

    1. MMseqs2 >= TRAIN_MIN_SEQ_ID under bidirectional coverage (cov-mode 0);
    2. the same under query-coverage only (cov-mode 2), which catches a short
       test chain sitting inside a long training chain;
    3. any shared exact TRAIN_KMER-mer.
    """
    d = os.path.join(work, f"vs_train_{tag}")
    os.makedirs(d, exist_ok=True)
    fa = write_fasta(os.path.join(d, "q.fasta"), seqs)
    hit: set[str] = set()
    for cov_mode in TRAIN_COV_MODES:
        out = os.path.join(d, f"hits_cov{cov_mode}.m8")
        subprocess.run([mmseqs, "easy-search", fa, train_fasta, out,
                        os.path.join(d, f"tmp{cov_mode}"),
                        "--min-seq-id", str(TRAIN_MIN_SEQ_ID),
                        "-c", str(TRAIN_MIN_COV), "--cov-mode", str(cov_mode),
                        "-e", str(TRAIN_EVALUE), "-s", "7.5",
                        "--max-seqs", "300", "-v", "1"], check=True)
        with open(out) as f:
            for line in f:
                p = line.split("\t")
                if len(p) >= 3 and float(p[2]) >= TRAIN_MIN_SEQ_ID:
                    hit.add(p[0])
    hit |= _kmer_hits(seqs, train_fasta)
    return hit


def _kmer_hits(seqs: dict[str, str], train_fasta: str) -> set[str]:
    """Ids sharing at least one exact TRAIN_KMER-mer with the training corpus."""
    idx: set[str] = set()
    seq = []
    with open(train_fasta) as f:
        for line in f:
            if line.startswith(">"):
                continue
            s = line.strip()
            for i in range(len(s) - TRAIN_KMER + 1):
                idx.add(s[i:i + TRAIN_KMER])
    del seq
    out = set()
    for k, s in seqs.items():
        for i in range(len(s) - TRAIN_KMER + 1):
            if s[i:i + TRAIN_KMER] in idx:
                out.add(k)
                break
    return out


# ---------------------------------------------------------------------------
# stage 3: fetch + admit through the FIXED rules
# ---------------------------------------------------------------------------

def download(pdb: str, dest_dir: str, retries: int = 6) -> str | None:
    """Fetch one mmCIF.gz with exponential backoff; name the entry on give-up."""
    out = os.path.join(dest_dir, f"{pdb}.cif.gz")
    if os.path.isfile(out) and os.path.getsize(out) > 0:
        return out
    url = RCSB_CIF.format(pdb=pdb.upper())
    last: BaseException | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                blob = r.read()
            gzip.decompress(blob)
            tmp = out + ".part"
            with open(tmp, "wb") as f:
                f.write(blob)
            os.replace(tmp, out)
            return out
        except (urllib.error.URLError, OSError, EOFError, gzip.BadGzipFile,
                http.client.HTTPException) as exc:  # IncompleteRead is not an OSError
            last = exc
            if attempt < retries - 1:
                time.sleep(min(30.0, 2.0 ** attempt))
    print(f"[download] {pdb} FAILED after {retries} attempts: {last!r}", flush=True)
    return None


def _admit_one(job):
    """Masked seq + length if admitted, else None. FIXED rules + mask fraction."""
    cif_gz, chain_id = job
    _, ch = cath.split_entry(chain_id)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as tmp:
            with gzip.open(cif_gz, "rb") as g:
                tmp.write(g.read())
            tmp_path = tmp.name
        chain = cath.parse_chain(tmp_path, ch)
        if not chain.passes_length_filter():
            return chain_id, None, "length"
        # Reject chains that are mostly non-standard or unmodelled: compare the
        # masked length against the MODELLED POLYMER length.
        # gemmi.Residue has no is_amino_acid() in the pinned 0.7.5 (that lives on
        # find_tabulated_residue), and calling it silently turned every chain
        # into a "parse" failure -- 0/1122 admitted on the first build. Chain
        # .get_polymer() is the stable API and is what the polymer length means.
        import gemmi
        doc = gemmi.cif.read(tmp_path)
        st = gemmi.make_structure_from_block(doc.sole_block())
        st.setup_entities()
        st.remove_alternative_conformations()
        modelled = 0
        for c in st[0]:
            if c.name == ch:
                modelled = len(c.get_polymer())
                break
        if modelled and len(chain) / modelled < MASKED_FRACTION_MIN:
            return chain_id, None, "masked_fraction"
        if not modelled:
            return chain_id, None, "no_polymer"
        return chain_id, chain.seq, None
    except Exception as exc:  # noqa: BLE001 - fail closed, but say why
        return chain_id, None, f"parse:{type(exc).__name__}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def strip_chain(cif_gz: str, chain_id: str, dest_dir: str) -> str | None:
    """Per-chain mmCIF, same storage convention as prep_cath.py."""
    import gemmi
    pdb, ch = cath.split_entry(chain_id)
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, f"{pdb}.{ch}.cif.gz")
    if os.path.isfile(out) and os.path.getsize(out) > 0:
        return out
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as tmp:
            with gzip.open(cif_gz, "rb") as g:
                tmp.write(g.read())
            tmp_path = tmp.name
        doc = gemmi.cif.read(tmp_path)
        st = gemmi.make_structure_from_block(doc.sole_block())
        st.setup_entities()
        for model in st:
            for name in [c.name for c in model if c.name != ch]:
                model.remove_chain(name)
        if not any(len(c) for m in st for c in m):
            return None
        st.setup_entities()
        text = st.make_mmcif_document().as_string()
        tmp_out = out + ".part"
        with gzip.open(tmp_out, "wt") as g:
            g.write(text)
        os.replace(tmp_out, out)
        return out
    except Exception:  # noqa: BLE001
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def manifest_payload(chain_ids: list[str], lengths: dict[str, int]) -> dict:
    """The original manifest encoding is part of the frozen input's SHA-256."""
    return {
        "split": "datesplit",
        "chains": chain_ids,
        "lengths": {cid: lengths[cid] for cid in chain_ids},
        "source": "RCSB PDB, deposition-date split",
        "admission": ("mask residues missing N/CA/C/O or non-standard, keep chain; "
                      f"then {cath.MIN_LEN} <= masked length <= {cath.MAX_LEN}; "
                      f"masked/modelled >= {MASKED_FRACTION_MIN}"),
    }


def replay(frozen_path: str, work: str, workers: int) -> int:
    """Materialize every frozen chain; never query, re-sample, or re-cluster."""
    with open(frozen_path) as stream:
        frozen = json.load(stream)
    chains = frozen["chains"]
    expected_hash = frozen["manifest_sha256"]
    if (frozen.get("schema") != json.loads(Path(os.environ.get("TASK_INVERSE_FOLDING_CONTRACT", "/opt/task_contracts/inverse_folding.json")).read_text())["datesplit_schema"]
            or not isinstance(chains, list) or not chains
            or any(not isinstance(cid, str) or not re.fullmatch(
                r"[a-z0-9]{4}\.[A-Za-z0-9]+", cid) for cid in chains)
            or chains != sorted(set(chains))
            or len(chains) != frozen["counts"]["final"]
            or len(chains) != frozen["pinned"]["target_n"]
            or not isinstance(expected_hash, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_hash)):
        raise SystemExit("invalid frozen date-split list, count, or manifest hash")

    hidden = os.path.join(work, "hidden")
    struct_dir = os.path.join(hidden, "structures")
    raw_dir = os.path.join(work, "_raw")
    os.makedirs(struct_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    pdbs = sorted({cath.split_entry(cid)[0] for cid in chains})
    got = {}
    print(f"[replay] fetching {len(pdbs)} entries for {len(chains)} frozen chains",
          flush=True)
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(download, pdb, raw_dir): pdb for pdb in pdbs}
        for n, future in enumerate(cf.as_completed(futures), 1):
            path = future.result()
            if path:
                got[futures[future]] = path
            if n % 200 == 0:
                print(f"[replay] fetched {n}/{len(pdbs)}", flush=True)
    missing = sorted(set(pdbs) - got.keys())
    if missing:
        raise SystemExit(f"frozen entries failed to download: {missing[:10]}")

    jobs = [(got[cath.split_entry(cid)[0]], cid) for cid in chains]
    lengths = {}
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for cid, seq, why in ex.map(_admit_one, jobs, chunksize=8):
            if seq is None:
                raise SystemExit(f"frozen chain {cid} no longer admitted: {why}")
            lengths[cid] = len(seq)

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(strip_chain, path, cid, struct_dir): cid
                   for path, cid in jobs}
        for future in cf.as_completed(futures):
            if not future.result():
                raise SystemExit(f"failed to strip frozen chain {futures[future]}")
    expected_files = {f"{cid}.cif.gz" for cid in chains}
    if set(os.listdir(struct_dir)) != expected_files:
        raise SystemExit("date-split structures contain missing or extra files")

    encoded = json.dumps(manifest_payload(chains, lengths)).encode("utf-8")
    actual_hash = hashlib.sha256(encoded).hexdigest()
    if actual_hash != expected_hash:
        raise SystemExit(f"date-split manifest hash mismatch: "
                         f"{actual_hash} != {expected_hash}")
    manifest_path = os.path.join(hidden, "manifest_test.json")
    with open(manifest_path + ".part", "wb") as stream:
        stream.write(encoded)
    os.replace(manifest_path + ".part", manifest_path)
    print(f"[replay] {len(chains)} chains; manifest sha256:{actual_hash}",
          flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the date-split OOD test set.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--replay", metavar="FROZEN_JSON",
                    help="replay the frozen chain list and verify its manifest "
                         "hash; no RCSB search, train extraction, or MMseqs run")
    ap.add_argument("--train-fasta", default=None,
                    help="masked train+val sequences; built if absent")
    ap.add_argument("--cath-structures",
                    default="/build/cath/data/cath/structures")
    ap.add_argument("--cath-manifests",
                    default="/build/cath/data/cath/manifests")
    ap.add_argument("--mmseqs", default="mmseqs",
                    help="MMseqs2 binary. The image pins release 18-8cc5c "
                         "(build 8cc5ce367b5638c4306c2d7cfc652dd099a4643f, "
                         "tarball sha256 bd9b0234da5949ad528d5b5f9ea4cda9c1e"
                         "23dce14b46c0791d4d919a76e61ce) on PATH; see "
                         "environment/Dockerfile. NOTE: the frozen pool was "
                         "built 2026-08-27 with an UNRECORDED mmseqs version, "
                         "so this pin makes future rebuilds reproducible but "
                         "does not retro-verify the frozen list.")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--target", type=int, default=TARGET_N)
    a = ap.parse_args()
    if a.workers < 1:
        ap.error("--workers must be positive")
    if a.replay:
        if a.target != TARGET_N:
            ap.error("--target cannot change a frozen replay")
        return replay(a.replay, a.out, a.workers)

    work = a.out
    os.makedirs(work, exist_ok=True)
    hidden = os.path.join(work, "hidden")
    struct_dir = os.path.join(hidden, "structures")
    raw_dir = os.path.join(work, "_raw")
    os.makedirs(struct_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    # ---- train reference sequences (masked, same rules as the scorer) ------
    train_fasta = a.train_fasta or os.path.join(work, "train_masked.fasta")
    if not os.path.isfile(train_fasta):
        print("[train] extracting masked train+val sequences", flush=True)
        chains = []
        for s in ("train", "val"):
            chains += json.load(open(os.path.join(a.cath_manifests, f"{s}.json")))["chains"]
        jobs = []
        for cid in chains:
            pdb, ch = cath.split_entry(cid)
            p = os.path.join(a.cath_structures, f"{pdb}.{ch}.cif.gz")
            if os.path.isfile(p):
                jobs.append((p, cid))
        seqs = {}
        with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
            for cid, seq, _ in ex.map(_admit_one, jobs, chunksize=32):
                if seq:
                    seqs[cid] = seq
        write_fasta(train_fasta, seqs)
        print(f"[train] {len(seqs)} sequences -> {train_fasta}", flush=True)
    n_train = sum(1 for line in open(train_fasta) if line.startswith(">"))

    # ---- stage 1: query ---------------------------------------------------
    ents = rcsb_query(work)
    meta = entity_metadata(ents, work)
    print(f"[query] {len(ents)} entities, {len(meta)} with metadata", flush=True)

    # ---- stage 2a: cheap dedup on deposited sequences ----------------------
    cand_seqs = {eid: m["seq"] for eid, m in meta.items()
                 if POLYMER_LEN_MIN <= len(m["seq"]) <= POLYMER_LEN_MAX}
    reps = mmseqs_cluster(a.mmseqs, cand_seqs, work, "pre")
    print(f"[dedup1] within-set {CLUSTER_MIN_SEQ_ID:.0%}: "
          f"{len(cand_seqs)} -> {len(reps)} clusters", flush=True)
    hit = mmseqs_vs_train(a.mmseqs, {r: cand_seqs[r] for r in reps},
                          train_fasta, work, "pre")
    reps = [r for r in reps if r not in hit]
    print(f"[dedup1] vs train {TRAIN_MIN_SEQ_ID:.0%}: dropped {len(hit)} "
          f"-> {len(reps)} candidates", flush=True)

    # ---- stage 3: fetch a buffer in frozen shuffled order, admit ----------
    order = sorted(reps)
    random.Random(SAMPLE_SEED).shuffle(order)
    buf = order[:int(a.target * BUFFER_MULT)]
    by_pdb = {}
    for eid in buf:
        by_pdb.setdefault(meta[eid]["pdb"], []).append(eid)
    print(f"[fetch] downloading {len(by_pdb)} entries", flush=True)
    got = {}
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(download, p, raw_dir): p for p in by_pdb}
        for n, fut in enumerate(cf.as_completed(futs), 1):
            path = fut.result()
            if path:
                got[futs[fut]] = path
            if n % 200 == 0:
                print(f"[fetch] {n}/{len(by_pdb)}", flush=True)

    jobs, jid = [], []
    for eid in buf:
        m = meta[eid]
        if m["pdb"] in got:
            jobs.append((got[m["pdb"]], f"{m['pdb']}.{m['chain']}"))
            jid.append(eid)
    admitted, seqs, reasons = [], {}, {}
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for eid, (cid, seq, why) in zip(jid, ex.map(_admit_one, jobs, chunksize=8)):
            if seq:
                admitted.append(eid)
                seqs[eid] = seq
            else:
                reasons[why] = reasons.get(why, 0) + 1
    print(f"[admit] {len(admitted)}/{len(jobs)} admitted, dropped={reasons}",
          flush=True)

    # ---- stage 2b: EXACT dedup on the masked sequences the scorer sees ----
    reps2 = set(mmseqs_cluster(a.mmseqs, seqs, work, "post"))
    hit2 = mmseqs_vs_train(a.mmseqs, seqs, train_fasta, work, "post")
    clean = [e for e in admitted if e in reps2 and e not in hit2]
    print(f"[dedup2] masked-sequence pass: {len(admitted)} -> {len(clean)} "
          f"(within-set dropped {len(admitted) - len(reps2 & set(admitted))}, "
          f"vs-train dropped {len(hit2)})", flush=True)

    # ---- stage 4: freeze --------------------------------------------------
    final = [e for e in buf if e in set(clean)][:a.target]
    if len(final) < a.target:
        print(f"[warn] only {len(final)} chains available (target {a.target})",
              flush=True)
    chain_ids, lengths = [], {}
    for eid in final:
        m = meta[eid]
        cid = f"{m['pdb']}.{m['chain']}"
        chain_ids.append(cid)
        lengths[cid] = len(seqs[eid])
    order_map = {f"{meta[e]['pdb']}.{meta[e]['chain']}": i for i, e in enumerate(final)}
    chain_ids.sort()

    print(f"[strip] {len(chain_ids)} chains -> per-chain mmCIF", flush=True)
    kept = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(strip_chain, got[cid.split(".")[0]], cid, struct_dir): cid
                for cid in chain_ids}
        for fut in cf.as_completed(futs):
            if fut.result():
                kept.append(futs[fut])
    chain_ids = sorted(kept)
    lengths = {c: lengths[c] for c in chain_ids}

    ls = sorted(lengths.values())
    stats = {"mean": round(sum(ls) / len(ls), 1), "median": ls[len(ls) // 2],
             "min": ls[0], "max": ls[-1], "p90": ls[int(0.90 * (len(ls) - 1))],
             "frac_le_100": round(sum(1 for x in ls if x <= 100) / len(ls), 3),
             "frac_le_300": round(sum(1 for x in ls if x <= 300) / len(ls), 3)}

    manifest = manifest_payload(chain_ids, lengths)
    with open(os.path.join(hidden, "manifest_test.json"), "w") as f:
        json.dump(manifest, f)

    frozen = {
        "schema": json.loads(Path(os.environ.get("TASK_INVERSE_FOLDING_CONTRACT", "/opt/task_contracts/inverse_folding.json")).read_text())["datesplit_schema"],
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pinned": {
            "cutoff_date": CUTOFF_DATE,
            "train_max_deposit_measured": TRAIN_MAX_DEPOSIT,
            "exptl_method": EXPTL_METHOD,
            "resolution_max": RESOLUTION_MAX,
            "single_chain_only": SINGLE_CHAIN_ONLY,
            "polymer_length_range": [POLYMER_LEN_MIN, POLYMER_LEN_MAX],
            "masked_fraction_min": MASKED_FRACTION_MIN,
            "cluster_min_seq_id": CLUSTER_MIN_SEQ_ID,
            "cluster_min_cov": CLUSTER_MIN_COV,
            "train_min_seq_id": TRAIN_MIN_SEQ_ID,
            "train_min_cov": TRAIN_MIN_COV,
            "train_cov_modes": list(TRAIN_COV_MODES),
            "train_kmer": TRAIN_KMER,
            "train_evalue": TRAIN_EVALUE,
            "sample_seed": SAMPLE_SEED,
            "target_n": a.target,
            "buffer_mult": BUFFER_MULT,
        },
        "counts": {
            "rcsb_entities": len(ents),
            "with_metadata": len(meta),
            "after_within_set_cluster": None,
            "after_vs_train": len(reps),
            "downloaded_buffer": len(buf),
            "admitted": len(admitted),
            "clean_after_masked_dedup": len(clean),
            "final": len(chain_ids),
            "train_reference_sequences": n_train,
        },
        "length_stats": stats,
        "chains": chain_ids,
        "folds_per_full_eval": len(chain_ids) * 8,
    }
    fp = os.path.join(work, "datesplit_frozen.json")
    with open(fp, "w") as f:
        json.dump(frozen, f, indent=2)
    frozen["manifest_sha256"] = sha256_file(os.path.join(hidden, "manifest_test.json"))
    with open(fp, "w") as f:
        json.dump(frozen, f, indent=2)
    print(json.dumps({k: v for k, v in frozen.items() if k != "chains"}, indent=2))
    print(f"[done] {fp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
