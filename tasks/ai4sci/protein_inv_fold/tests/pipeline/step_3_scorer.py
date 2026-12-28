"""Step 3 - the trusted metric. Scores; never runs agent code.

Loads the pristine scoring library from ``tests/_handout/lib/scoring.py`` by
absolute path (never ``import lib.scoring`` off /app), builds the hidden
backbone bundle from the grader-only structures, and recomputes every number
itself. Values the submission reports are ignored - it only ever hands back
sequences.
"""
from __future__ import annotations

import hashlib
import heapq
import importlib.util
import json
import os
import shutil
import tempfile
import subprocess
import sys

HIDDEN_DIR = os.environ.get("TASK_HIDDEN_DIR", "/opt/task_grader/hidden")
NUM_SEQS = 8


def _load_fixed(tests_dir: str, relpath: str, name: str):
    """Import a pristine _handout module by absolute path."""
    path = os.path.join(tests_dir, "_handout", relpath)
    if not os.path.isfile(path):
        raise RuntimeError(f"pristine module missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    # Register BEFORE exec: @dataclass resolves annotations via
    # sys.modules[cls.__module__], which is None for an unregistered module.
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_scoring(tests_dir: str):
    return _load_fixed(tests_dir, os.path.join("lib", "scoring.py"), "_task_scoring")


def load_cath(tests_dir: str):
    return _load_fixed(tests_dir, os.path.join("lib", "cath.py"), "_task_cath")


def hidden_manifest(tests_dir: str, hidden_dir: str | None = None,
                    *, secondary: bool = False) -> list[str]:
    """Read a scored pool only after checking its required manifest pin.

    Hash and parse the same bytes. Both verifier pools and the loop_test primary
    subset use this path; an absent or invalid pin also fails closed.
    """
    pool = "secondary" if secondary else "primary"
    try:
        with open(os.path.join(tests_dir, "ladder", "spec.json")) as f:
            cfg = json.load(f)
        want = (cfg["secondary_held_out"]["manifest_sha256"] if secondary else
                cfg["held_out"]["manifest_sha256"]["test"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{pool} manifest pin missing or unreadable") from exc
    if isinstance(want, str):
        want = want.removeprefix("sha256:")
    if (not isinstance(want, str) or len(want) != 64
            or any(c not in "0123456789abcdef" for c in want)):
        raise RuntimeError(f"{pool} manifest pin is not a SHA-256 digest")

    path = os.path.join(hidden_dir if hidden_dir is not None else HIDDEN_DIR,
                        "manifest_test.json")
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as exc:
        raise RuntimeError(f"{pool} hidden manifest missing or unreadable: {path}") from exc
    got = hashlib.sha256(raw).hexdigest()
    if got != want:
        raise RuntimeError(
            f"{pool} manifest hash {got[:16]} != pinned {want[:16]}: "
            "the pool on disk differs from the frozen benchmark")
    doc = json.loads(raw)
    chains = doc.get("chains")
    if not isinstance(chains, list) or not chains:
        raise RuntimeError(f"{pool} hidden manifest has no chains")
    return chains


def stratified_subset(chain_ids: list[str], lengths: dict[str, int], k: int,
                      seed: int = 0, classes: dict[str, str] | None = None) -> list[str]:
    """Deterministic stratified draw of ``k`` chains - the ONLY sanctioned way to
    pick a sub-pool.

    Taking the head of the manifest (``chain_ids[:k]``) is NOT acceptable and was a
    real bug: the manifest is alphabetical, which is length-biased short, and the
    score rises monotonically with chain length. Measured 2026-08-18 on the
    baseline rung - head-300 median length 110 vs 130 pool-wide, and reweighting to
    the pool's length distribution moved the composite by ~0.009, i.e. the same
    order as tie_tolerance (0.01). The subset convention alone could consume the
    whole tolerance.

    Strata = CATH class x length decile when ``classes`` is available, else length
    decile alone. Chains are drawn proportionally from each stratum, deficits are
    filled in a fixed order, and everything is sorted first, so the result depends
    only on (chain set, lengths, k, seed).
    """
    import hashlib
    ids = sorted(c for c in chain_ids if c in lengths)
    if k >= len(ids):
        return ids
    ordered = sorted(ids, key=lambda c: (lengths[c], c))
    decile = {c: min(9, (i * 10) // len(ordered)) for i, c in enumerate(ordered)}

    strata: dict[tuple, list[str]] = {}
    for c in ids:
        key = ((classes or {}).get(c, "_"), decile[c])
        strata.setdefault(key, []).append(c)

    picked: list[str] = []
    for key in sorted(strata):
        pool = sorted(strata[key])
        want = round(k * len(pool) / len(ids))
        # Deterministic pseudo-random order inside the stratum, seeded by key+seed.
        pool.sort(key=lambda c: hashlib.sha256(
            f"{seed}:{key}:{c}".encode()).hexdigest())
        picked.extend(pool[:want])

    if len(picked) < k:
        rest = sorted(set(ids) - set(picked),
                      key=lambda c: hashlib.sha256(f"{seed}:fill:{c}".encode()).hexdigest())
        picked.extend(rest[:k - len(picked)])
    return sorted(picked[:k])


def hidden_lengths(hidden_dir: str = HIDDEN_DIR) -> dict[str, int]:
    """Masked native lengths from the hidden manifest (grader-side only)."""
    path = os.path.join(hidden_dir, "manifest_test.json")
    with open(path) as f:
        doc = json.load(f)
    return {k: int(v) for k, v in (doc.get("lengths") or {}).items()}


def hidden_classes(hidden_dir: str = HIDDEN_DIR) -> dict[str, str]:
    """CATH class per chain, when the build emitted it. Empty dict otherwise."""
    path = os.path.join(hidden_dir, "manifest_test.json")
    with open(path) as f:
        doc = json.load(f)
    return {k: str(v) for k, v in (doc.get("classes") or {}).items()}


def build_bundle(tests_dir: str, chain_ids: list[str], out_dir: str,
                 hidden_dir: str = HIDDEN_DIR,
                 *, private_dir: str, include_native_seq: bool = False,
                 tag: str = "") -> tuple[str, dict, str]:
    """Write public coordinates to out_dir and scoring references to private_dir.

    Only out_dir may be handed to the candidate executor. private_dir must be
    a separate grader-owned tree, never an input mount or candidate workspace.

    ``include_native_seq`` is False for every scored pool: the submission gets
    coordinates and a length, never the answer.

    Returns (bundle_path, natives, native_pdb_dir).
    """
    public_root, private_root = map(os.path.realpath, (out_dir, private_dir))
    if os.path.commonpath((public_root, private_root)) in (public_root, private_root):
        raise ValueError("candidate workspace and private scoring directory must be separate trees")
    cath = load_cath(tests_dir)
    struct_dir = os.path.join(hidden_dir, "structures")
    # The candidate may retain its own caches between pools. Keep each pool's
    # public bundle distinct, and put ALL native references outside that work.
    native_pdb_dir = os.path.join(private_dir, f"native_pdb{tag}")
    os.makedirs(native_pdb_dir, exist_ok=True)

    chains, natives = [], {}
    for cid in chain_ids:
        _, ch_name = cath.split_entry(cid)
        # Per-chain files (see lib/manifest.py): one chain per file, so the
        # hidden pool cannot ride along inside a shared multi-chain entry.
        path = next((q for q in (os.path.join(struct_dir, f"{cid}.cif.gz"),
                                 os.path.join(struct_dir, f"{cid}.cif"))
                     if os.path.isfile(q)), None)
        if path is None:
            raise RuntimeError(f"hidden structure missing for {cid}")
        chain = cath.parse_chain(path, ch_name)
        if not chain.passes_length_filter():
            raise RuntimeError(f"frozen hidden chain {cid} no longer passes the length filter")
        chain.write_backbone_pdb(os.path.join(native_pdb_dir, f"{cid}.pdb"))
        natives[cid] = chain.seq
        entry = {"chain_id": cid, "length": len(chain),
                 "coords": [[list(c[a]) for a in cath.BACKBONE] for c in chain.coords]}
        if include_native_seq:
            entry["seq"] = chain.seq
        chains.append(entry)

    if not chains:
        raise RuntimeError("hidden pool is empty after the length filter")
    os.makedirs(out_dir, exist_ok=True)
    bundle_path = os.path.join(out_dir, f"backbones{tag}.json")
    # A previous candidate call may have created this name as a symlink.
    # Replace the directory entry; never truncate the link's external target.
    with tempfile.TemporaryDirectory(prefix=".task_backbones_", dir=out_dir) as stage:
        staged = os.path.join(stage, "backbones.json")
        with open(staged, "w") as f:
            json.dump({"chains": chains, "num_seqs": NUM_SEQS}, f)
        os.replace(staged, bundle_path)
    return bundle_path, natives, native_pdb_dir


def _visible_gpus() -> int:
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return len([x for x in env.split(",") if x.strip() != ""])
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:  # noqa: BLE001
        return 0


def scoring_shards(lengths: dict[str, int], n_shards: int) -> list[list[str]]:
    """Balance the expensive long chains across GPUs, deterministically.

    Folding time was measured to grow approximately as length**2.2. Assigning
    alphabetically distributes chain counts, but left the secondary pool's two
    shards with 47% / 53% of the estimated work. Longest-first scheduling keeps
    both GPUs working until close to the end of a pass.

    Every chain's eight designs still form the same batch of eight. The order
    of chains on a GPU changes; their batch-mates and padding do not.
    """
    if n_shards < 1:
        raise ValueError("n_shards must be positive")
    shards = [[] for _ in range(n_shards)]
    loads = [(0.0, i) for i in range(n_shards)]
    for cid in sorted(lengths, key=lambda c: (-lengths[c], c)):
        cost, i = heapq.heappop(loads)
        shards[i].append(cid)
        heapq.heappush(loads, (cost + lengths[cid] ** 2.2, i))
    return [sorted(shard) for shard in shards]


def _reap_shards(procs: list[subprocess.Popen], active: list[str]) -> None:
    """Reap our wrappers; require their whole-subtree cleanup acknowledgement."""
    for pr in procs:
        if pr.poll() is None:
            try:
                pr.terminate()
            except ProcessLookupError:
                pass
    unreaped = []
    for pr, marker in zip(procs, active):
        try:
            try:
                pr.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    pr.kill()
                except ProcessLookupError:
                    pass
                pr.wait(timeout=5)
        except subprocess.TimeoutExpired:
            unreaped.append(pr.pid)
        else:
            try:
                with open(marker) as stream:
                    acknowledged = stream.read() == "reaped\n"
            except OSError:
                acknowledged = False
            if acknowledged:
                os.unlink(marker)
        finally:
            pr.stdout.close()
            pr.stderr.close()
    if unreaped or any(os.path.exists(path) for path in active):
        raise RuntimeError(
            f"scoring shards did not confirm teardown; retaining scratch (unreaped: {unreaped})")


def remove_scoring_scratch(path: str) -> None:
    """Delete a private scoring tree only after all owned work was reaped.

    Callers also own the enclosing directory, and secondary scoring may have
    converted its exception to an error result. Keep the acknowledgement on
    disk so those outer finally blocks cannot erase a failed teardown's files.
    """
    for _root, _dirs, files in os.walk(path):
        if any(name.startswith(".pif-shard-") and name.endswith(".active")
               for name in files):
            print("scoring teardown unconfirmed; retaining private scratch", file=sys.stderr)
            return
    shutil.rmtree(path, ignore_errors=True)


def score(tests_dir: str, designs: dict, natives: dict, native_pdb_dir: str,
          *, num_seqs: int = NUM_SEQS, device: str = "cuda",
          scratch: str | None = None):
    """The one authoritative scoring call. Raises ScoringError on any malformed
    submission; callers turn that into reward 0.

    Folds across EVERY visible GPU. The contract grants two cards for the whole
    verify and scoring used one, which measured 6.63 h of folding for the two
    scored pools - over the 8 h wall - against 3.43 h on two cards. Sharding is
    exact: PoolScore is a list of independent per-chain records and every
    aggregate is a property over that list, so disjoint subsets concatenate.
    One visible GPU (or any failure to shard) falls back to the in-process path,
    so loop_test and single-card runs are unaffected.
    """
    scoring = load_scoring(tests_dir)
    scoring.validate_designs(designs, {c: len(s) for c, s in natives.items()}, num_seqs)
    n_gpu = _visible_gpus()
    if n_gpu < 2 or not designs:
        return scoring.score_pool(designs, natives, native_pdb_dir,
                                  n_seqs=num_seqs, device=device, scratch=scratch)

    own = scratch is None
    scratch = scratch or tempfile.mkdtemp(prefix="task_pif_score_")
    os.makedirs(scratch, exist_ok=True)
    procs = []
    active = []
    try:
        payload = os.path.join(scratch, "shard_payload.json")
        with open(payload, "w") as f:
            json.dump({"designs": designs, "natives": natives,
                       "native_pdb_dir": native_pdb_dir,
                       "num_seqs": int(num_seqs), "scratch": scratch,
                       "shards": scoring_shards(
                           {c: len(natives[c]) for c in designs}, n_gpu)}, f)
        vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        devs = ([x.strip() for x in vis.split(",") if x.strip()] if vis
                else [str(i) for i in range(n_gpu)])
        outs = []
        for i, dev in enumerate(devs):
            out_i = os.path.join(scratch, f"shard_{i}.json")
            outs.append(out_i)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=dev)
            fd, marker = tempfile.mkstemp(prefix=".pif-shard-", suffix=".active", dir=scratch)
            os.close(fd)
            # Popen can raise after creating a child. Keep its marker when the
            # constructor fails: we have no handle to confirm wrapper teardown.
            pr = subprocess.Popen(
                [sys.executable, os.path.join(os.path.dirname(__file__), "shard_supervisor.py"),
                 str(os.getpid()), marker,
                 sys.executable, os.path.join(tests_dir, "score_shard.py"),
                 tests_dir, payload, str(i), str(len(devs)), out_i],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            procs.append(pr)
            active.append(marker)
        rows = []
        for i, pr in enumerate(procs):
            _o, err = pr.communicate()
            if pr.returncode != 0 or not os.path.isfile(outs[i]):
                tail = (err or b"").decode("utf-8", "replace").strip().splitlines()[-8:]
                # Fail closed: a silently dropped shard would mean a pool mean
                # taken over half the chains, which looks like a plausible score.
                raise scoring.ScoringError(
                    f"scoring shard {i}/{len(devs)} failed: " + " | ".join(tail))
            with open(outs[i]) as f:
                rows.extend(json.load(f)["rows"])
        got = {r["chain_id"] for r in rows}
        want = set(designs)
        if got != want:
            raise scoring.ScoringError(
                f"sharded scoring covered {len(got)} of {len(want)} chains "
                f"(missing {sorted(want - got)[:5]})")
        cls = scoring.ChainScore
        pool = scoring.PoolScore(
            chains=[cls(chain_id=r["chain_id"], nsr=r["nsr"], sctm=r["sctm"],
                        scrmsd=r.get("scrmsd", float("nan")))
                    for r in sorted(rows, key=lambda r: r["chain_id"])])
        return pool
    finally:
        _reap_shards(procs, active)
        if own:
            remove_scoring_scratch(scratch)
