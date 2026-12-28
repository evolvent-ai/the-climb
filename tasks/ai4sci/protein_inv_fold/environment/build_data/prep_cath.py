#!/usr/bin/env python3
"""Build the CATH 4.3 data layer for protein_inv_fold. Run at IMAGE BUILD time.

Produces the split that makes the anti-leak contract structural rather than
advisory:

    /data/cath/structures/<pdb>.cif.gz          train + val ONLY
    /data/cath/manifests/train.json
    /data/cath/manifests/val.json
    /opt/task_grader/hidden/structures/<pdb>.cif.gz   TEST ONLY
    /opt/task_grader/hidden/manifest_test.json
    <out>/build_manifest.json                   hashes + counts, signed into spec.json

Test structures never land under /data, so during the verifier's retrain the
held-out topologies are absent from the filesystem.

Split provenance (measured 2026-08-14, recorded in solution/reference.md): the
published fair-esm splits.json ALREADY carries the paper's cross-split topology
dedup - overlap is zero in all three pairs against cath-domain-list-v4_3_0.txt -
so it is pinned as published rather than reproducing the paper's smaller
16,153/1,457/1,797 triple, whose residual difference is unreproducible
implementation-side parse failure.

Chains are admitted by the SAME rules the scorer uses, imported from the fixed
environment/lib/cath.py: mask residues lacking any of N/CA/C/O, keep the chain,
then apply the [30, 500] length filter to the masked length.

    python environment/build_data/prep_cath.py --out /tmp/cathbuild --limit 40   # smoke
    python environment/build_data/prep_cath.py --out /build/cath                 # full
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import sys
import tempfile
import time
import http.client
import urllib.error
import urllib.request

SPLITS_URL = ("https://dl.fbaipublicfiles.com/fair-esm/data/"
              "cath4.3_topologysplit_202206/splits.json")
SPLITS_SHA256 = "444c6a88599f331705b09c947f8e48bd7147b77437ee2e2e375ce26c2c7b2501"
RCSB_CIF = "https://files.rcsb.org/download/{pdb}.cif.gz"
# The 2026-09-16 revision of 4AC9 changes chain C's masked length from 467
# to 471. Replay the archived structure used by the frozen training manifest;
# its original manifest hash is recovered without changing any data/score pin.
STRUCTURE_PINS = {
    "4ac9": {
        "url": "https://files-versioned.wwpdb.org/pdb_versioned/data/entries/"
               "ac/pdb_00004ac9/pdb_00004ac9_xyz_v1-1.cif.gz",
        "sha256": "9f6e8b1848f61e1d7d10b5700e65235b96456914b174f3aa63e5408718f0154d",
    },
}

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
from lib import cath  # noqa: E402  the FIXED admission rules


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_splits(cache: str) -> dict:
    path = os.path.join(cache, "splits.json")
    if not os.path.isfile(path):
        os.makedirs(cache, exist_ok=True)
        with urllib.request.urlopen(SPLITS_URL, timeout=120) as r, open(path, "wb") as f:
            f.write(r.read())
    got = sha256_file(path)
    if got != SPLITS_SHA256:
        raise SystemExit(f"splits.json hash mismatch: {got} != {SPLITS_SHA256}")
    with open(path) as f:
        return json.load(f)


def download(pdb: str, dest_dir: str, retries: int = 6) -> str | None:
    """Fetch one mmCIF.gz. Returns the path, or None after retries.

    A full build issues ~20k fetches over the WAN, so transient resets are
    expected; retry with exponential backoff and name the entry that gives up,
    because a silent drop changes the manifest hash and fails the build later.
    """
    out = os.path.join(dest_dir, f"{pdb}.cif.gz")
    pin = STRUCTURE_PINS.get(pdb.lower())
    if (os.path.isfile(out) and os.path.getsize(out) > 0
            and (pin is None or sha256_file(out) == pin["sha256"])):
        return out
    url = pin["url"] if pin else RCSB_CIF.format(pdb=pdb.upper())
    last: BaseException | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                blob = r.read()
            gzip.decompress(blob)              # integrity check before we keep it
            if pin and hashlib.sha256(blob).hexdigest() != pin["sha256"]:
                raise ValueError(f"{pdb}: archived structure sha256 does not match pin")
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


def admit(cif_gz: str, chain_id: str) -> int | None:
    """Masked length if the chain is admitted, else None. Uses the FIXED rules."""
    _, ch = cath.split_entry(chain_id)
    with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as tmp:
        try:
            with gzip.open(cif_gz, "rb") as g:
                tmp.write(g.read())
            tmp.flush()
            chain = cath.parse_chain(tmp.name, ch)
        except (cath.CathError, OSError, EOFError):
            return None
        finally:
            os.unlink(tmp.name)
    return len(chain) if chain.passes_length_filter() else None


def strip_chain(cif_gz: str, chain_id: str, dest_dir: str) -> str | None:
    """Write a mmCIF containing ONLY this chain, gzipped, as <pdb>.<chain>.cif.gz.

    THIS IS A SECURITY BOUNDARY, not a storage convenience. The ESM-IF split is
    chain-level, and 69 PDB entries carry chains in BOTH train/val and test (83
    test chains, 4.4% of the pool). Storing whole entries would put those test
    chains' coordinates AND their native sequences inside /data, where the
    verifier's retrain can read them. Per-chain files make the isolation physical.
    """
    import gemmi
    pdb, ch = cath.split_entry(chain_id)
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, f"{pdb}.{ch}.cif.gz")
    # A resumed build may have stripped the current RCSB revision before its
    # raw cache was corrected to the pinned archive. Regenerate those chains.
    if (pdb not in STRUCTURE_PINS and os.path.isfile(out)
            and os.path.getsize(out) > 0):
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
    except Exception:  # noqa: BLE001 - fail closed: an unstrippable chain is dropped
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _admit_one(job):
    """Picklable worker for the parallel admit phase."""
    cif_gz, chain_id = job
    return admit(cif_gz, chain_id)


def build_split(name: str, chains: list[str], struct_dir: str, workers: int,
                raw_dir: str) -> dict:
    os.makedirs(struct_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    by_pdb: dict[str, list[str]] = {}
    for c in chains:
        by_pdb.setdefault(cath.split_entry(c)[0], []).append(c)

    print(f"[{name}] {len(chains)} chains / {len(by_pdb)} entries", flush=True)
    got: dict[str, str] = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download, p, raw_dir): p for p in by_pdb}
        done = 0
        for fut in cf.as_completed(futs):
            pdb = futs[fut]
            path = fut.result()
            if path:
                got[pdb] = path
            done += 1
            if done % 250 == 0:
                print(f"[{name}] fetched {done}/{len(by_pdb)}", flush=True)

    admitted, lengths, dropped = [], {}, {"download": 0, "parse_or_filter": 0}
    todo = []
    for pdb, cids in sorted(by_pdb.items()):
        if pdb not in got:
            dropped["download"] += len(cids)
            continue
        todo.extend((got[pdb], cid) for cid in cids)

    # Parsing dominates the wall for a full build (>20k chains), so fan it out.
    # Processes, not threads: gemmi parsing is CPU-bound.
    import concurrent.futures as _cf
    with _cf.ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_admit_one, todo, chunksize=32))
    for (_, cid), n in zip(todo, results):
        if n is None:
            dropped["parse_or_filter"] += 1
        else:
            admitted.append(cid)
            lengths[cid] = n
    admitted.sort()
    print(f"[{name}] admitted {len(admitted)}/{len(chains)}  dropped={dropped}", flush=True)

    # Strip each admitted chain into its own file. Whole entries stay in
    # raw_dir, which is build-only scratch and is never shipped in the image.
    print(f"[{name}] stripping {len(admitted)} chains -> per-chain mmCIF", flush=True)
    stripped, lost = [], 0
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(strip_chain, got[cath.split_entry(c)[0]], c, struct_dir): c
                for c in admitted}
        for fut in cf.as_completed(futs):
            if fut.result():
                stripped.append(futs[fut])
            else:
                lost += 1
    if lost:
        dropped["strip"] = lost
    admitted = sorted(stripped)
    lengths = {c: lengths[c] for c in admitted}
    keep = {cath.split_entry(c)[0] for c in admitted}

    ls = sorted(lengths.values())
    stats = {}
    if ls:
        stats = {"mean": round(sum(ls) / len(ls), 1), "median": ls[len(ls) // 2],
                 "min": ls[0], "max": ls[-1],
                 "p90": ls[int(0.90 * (len(ls) - 1))]}
    return {"split": name, "issued": len(chains), "admitted": len(admitted),
            "dropped": dropped, "entries_kept": len(keep),
            "chains": admitted, "lengths": lengths, "length_stats": stats}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the protein_inv_fold CATH data layer.")
    ap.add_argument("--out", required=True, help="build root")
    ap.add_argument("--data-dir", default=None, help="default <out>/data/cath")
    ap.add_argument("--hidden-dir", default=None, help="default <out>/hidden")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke mode: cap chains per split")
    ap.add_argument("--expect", metavar="SPEC_JSON", default=None,
                    help="ladder spec.json; fail here (not in a later build layer) "
                         "if admitted counts or manifest hashes differ from its pins")
    a = ap.parse_args()

    data_dir = a.data_dir or os.path.join(a.out, "data", "cath")
    hidden_dir = a.hidden_dir or os.path.join(a.out, "hidden")
    cache = os.path.join(a.out, "_cache")
    os.makedirs(os.path.join(data_dir, "manifests"), exist_ok=True)
    os.makedirs(hidden_dir, exist_ok=True)

    splits = fetch_splits(cache)
    sel = lambda k: (splits[k][:a.limit] if a.limit else splits[k])  # noqa: E731

    report = {}
    # train + val share /data; test is written ONLY into the grader tree.
    for name, key, sdir in (("train", "train", os.path.join(data_dir, "structures")),
                            ("val", "validation", os.path.join(data_dir, "structures")),
                            ("test", "test", os.path.join(hidden_dir, "structures"))):
        r = build_split(name, sel(key), sdir, a.workers,
                        raw_dir=os.path.join(cache, "raw"))
        report[name] = r
        payload = {"split": name, "chains": r["chains"], "lengths": r["lengths"],
                   "source": "fair-esm cath4.3_topologysplit_202206/splits.json",
                   "splits_sha256": SPLITS_SHA256,
                   "admission": "mask residues missing N/CA/C/O, keep chain; "
                                f"then {cath.MIN_LEN} <= masked length <= {cath.MAX_LEN}"}
        dest = (os.path.join(hidden_dir, "manifest_test.json") if name == "test"
                else os.path.join(data_dir, "manifests", f"{name}.json"))
        with open(dest, "w") as f:
            json.dump(payload, f)
        print(f"[{name}] manifest -> {dest}", flush=True)

    # Leak check: no test structure may exist under /data.
    # Chain-level leak check. Entry-level sharing is EXPECTED (69 entries carry
    # chains on both sides of the split); what must never happen is a test CHAIN
    # file landing under /data.
    test_chains = set(report["test"]["chains"])
    data_struct = os.path.join(data_dir, "structures")
    present = {f[:-7] for f in os.listdir(data_struct) if f.endswith(".cif.gz")}
    intruders = sorted(test_chains & present)
    if intruders:
        raise SystemExit(f"LEAK: {len(intruders)} test chains under /data: {intruders[:5]}")
    shared = ({cath.split_entry(c)[0] for c in test_chains}
              & {cath.split_entry(c)[0] for c in present})
    print(f"[check] no test CHAIN under {data_struct}; "
          f"{len(shared)} entries shared at entry level (expected, now harmless)",
          flush=True)

    build = {
        "splits_url": SPLITS_URL, "splits_sha256": SPLITS_SHA256,
        "structure_pins": STRUCTURE_PINS,
        "admission": {"mask": "residue missing any of N/CA/C/O is dropped, chain kept",
                      "length_filter": [cath.MIN_LEN, cath.MAX_LEN]},
        "counts": {k: {"issued": v["issued"], "admitted": v["admitted"],
                       "dropped": v["dropped"], "length_stats": v["length_stats"]}
                   for k, v in report.items()},
        "manifest_sha256": {
            "train": sha256_file(os.path.join(data_dir, "manifests", "train.json")),
            "val": sha256_file(os.path.join(data_dir, "manifests", "val.json")),
            "test": sha256_file(os.path.join(hidden_dir, "manifest_test.json")),
        },
        "folds_full_eval": report["test"]["admitted"] * 8,
    }
    out_path = os.path.join(a.out, "build_manifest.json")
    with open(out_path, "w") as f:
        json.dump(build, f, indent=2)
    print(json.dumps(build["counts"], indent=2))
    print(f"folds for a full eval: {build['folds_full_eval']:,}")
    print(f"[done] {out_path}")

    # Fail inside this build step when the result does not match the pins. A
    # later verification layer would leave this one cached with bad output, and
    # every rebuild would then fail at the same place until the cache is broken.
    if a.expect:
        with open(a.expect) as f:
            held = json.load(f)["held_out"]
        bad = []
        for k in ("train", "val", "test"):
            if report[k]["admitted"] != held["admitted"][k]:
                bad.append(f"{k}: admitted {report[k]['admitted']} != {held['admitted'][k]}"
                           f" (dropped={report[k]['dropped']})")
            if build["manifest_sha256"][k] != held["manifest_sha256"][k]:
                bad.append(f"{k}: manifest sha256 {build['manifest_sha256'][k][:16]} != "
                           f"pinned {held['manifest_sha256'][k][:16]}")
        if bad:
            raise SystemExit("[expect] CATH build does not match the pins:\n  " + "\n  ".join(bad))
        print("[expect] admitted counts and manifest hashes match the pins", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
