"""EDITABLE - the training loop.

Contract (called by the FIXED interface.py, never directly by the grader):

    train(manifest_path, val_manifest_path, data_root, out_dir,
          wall_sec, seed, config) -> None

It must leave a checkpoint under ``out_dir``. Everything else - optimiser,
schedule, loss, curriculum, batching, how many of the issued chains you use, how
you spend the wall - is yours.

Two hard boundaries, both enforced by the grader:

  * ``wall_sec`` is a hard wall across BOTH GPUs. Overrunning it scores 0, so
    checkpoint as you go and stop in time. It is not GPU-hours: one card or two,
    the same 2h clock runs.
  * Training data comes only from the issued manifests, resolved through
    ``lib.manifest.ChainManifest.structure_path``. The hidden test structures do
    not exist on this filesystem during the verifier's retrain, and the chains
    you touch are audited against the manifest afterwards.

The starter below is intentionally plain: cross-entropy on the full sequence,
Adam, no schedule, no early stopping, no length curriculum.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import cath, manifest as manifest_lib   # noqa: E402  (fixed public helpers)
from model import build_model, NUM_AA            # noqa: E402

AA_INDEX = {a: i for i, a in enumerate(cath.THREE_TO_ONE and "ACDEFGHIKLMNPQRSTVWY")}


def _stratified(ids: list[str], k: int, seed: int = 0) -> list[str]:
    """Deterministic spread-out draw of k ids (no length data here, so stride the
    sorted list rather than take its head)."""
    ids = sorted(ids)
    if k >= len(ids):
        return ids
    step = len(ids) / k
    return [ids[int(i * step)] for i in range(k)]


def _load_chains(mf: manifest_lib.ChainManifest, max_len: int, limit: int | None = None,
                 only: set | None = None):
    """Parse issued chains into (coords, seq) tensors, skipping unusable ones."""
    out = []
    ids = mf.chains if limit is None else mf.chains[:limit]
    if only is not None:
        ids = [c for c in mf.chains if c in only]
    for cid in ids:
        try:
            path = mf.structure_path(cid)
            _, ch_name = cath.split_entry(cid)
            chain = cath.parse_chain(path, ch_name)
        except (manifest_lib.ManifestError, cath.CathError):
            continue
        if not chain.passes_length_filter() or len(chain) > max_len:
            continue
        coords = torch.tensor(
            [[c[a] for a in cath.BACKBONE] for c in chain.coords], dtype=torch.float32)
        labels = torch.tensor([AA_INDEX[a] for a in chain.seq], dtype=torch.long)
        out.append((cid, coords, labels))
    return out


def _batches(items, batch_tokens: int, rng: random.Random):
    """Length-bucketed batches: sort by length, pack up to batch_tokens residues."""
    items = sorted(items, key=lambda x: len(x[2]))
    groups, cur, cur_max = [], [], 0
    for it in items:
        L = len(it[2])
        if cur and (max(cur_max, L) * (len(cur) + 1) > batch_tokens):
            groups.append(cur)
            cur, cur_max = [], 0
        cur.append(it)
        cur_max = max(cur_max, L)
    if cur:
        groups.append(cur)
    rng.shuffle(groups)
    return groups


def _collate(group, device):
    L = max(len(x[2]) for x in group)
    B = len(group)
    coords = torch.zeros(B, L, 4, 3)
    labels = torch.full((B, L), -100, dtype=torch.long)
    mask = torch.zeros(B, L)
    for i, (_, c, y) in enumerate(group):
        n = len(y)
        coords[i, :n], labels[i, :n], mask[i, :n] = c, y, 1.0
    return coords.to(device), labels.to(device), mask.to(device)


def train(manifest_path: str, val_manifest_path: str, data_root: str,
          out_dir: str, wall_sec: float, seed: int, config: dict) -> None:
    t0 = time.time()
    tcfg = (config or {}).get("train", {})
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mdir, sdir = os.path.dirname(manifest_path), os.path.join(data_root, "structures")
    train_mf = manifest_lib.ChainManifest.load("train", manifest_dir=mdir, structure_dir=sdir)
    val_mf = manifest_lib.ChainManifest.load("val", manifest_dir=mdir, structure_dir=sdir)

    max_len = int(tcfg.get("max_len", 500))
    print(f"[train] parsing {len(train_mf)} train / {len(val_mf)} val chains", flush=True)
    train_items = _load_chains(train_mf, max_len)
    # Deterministic length-stratified val subset. The alphabetical head is
    # length-biased short and the score rises with length, so a head slice makes
    # the val curve - which drives checkpoint selection - unrepresentative.
    val_ids = _stratified(val_mf.chains, int(tcfg.get("val_limit", 200)))
    val_items = _load_chains(val_mf, max_len, only=set(val_ids))
    if not train_items:
        raise RuntimeError("no usable training chains")
    print(f"[train] usable: {len(train_items)} train, {len(val_items)} val", flush=True)

    model = build_model(config).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[train] parameters: {n_par:,}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=float(tcfg.get("lr", 1e-3)),
                           weight_decay=float(tcfg.get("weight_decay", 0.0)))
    use_amp = bool(tcfg.get("amp", True)) and device == "cuda"
    ckpt_path = os.path.join(out_dir, "model.pt")

    last_path = os.path.join(out_dir, "last.pt")

    def save(epoch: int, val_loss: float, *, best_so_far: bool) -> None:
        """Write the checkpoint(s). ``model.pt`` is ALWAYS the best-val weights and
        carries that epoch's own loss; ``last.pt`` is the most recent state.

        Keeping these apart matters: writing the current weights under the best
        loss label (the previous behaviour) both scored a worse model and produced
        metadata that disagreed with the tensors."""
        blob = {"state_dict": model.state_dict(), "config": config,
                "epoch": epoch, "val_loss": val_loss}
        torch.save(blob, last_path)
        if best_so_far:
            torch.save(blob, ckpt_path)

    save(0, float("inf"), best_so_far=True)   # always leave something scoreable
    best = float("inf")
    for epoch in range(1, int(tcfg.get("max_epochs", 200)) + 1):
        model.train()
        tot, seen = 0.0, 0
        for group in _batches(train_items, int(tcfg.get("batch_tokens", 6000)), rng):
            if time.time() - t0 > wall_sec * 0.95:
                print(f"[train] wall reached at epoch {epoch}", flush=True)
                save(epoch, float("nan"), best_so_far=False)   # keep the best weights
                _finish(train_mf, val_mf, out_dir)
                return
            coords, labels, mask = _collate(group, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(coords, mask)
                loss = F.cross_entropy(logits.reshape(-1, NUM_AA), labels.reshape(-1),
                                       ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.get("grad_clip", 1.0)))
            opt.step()
            tot += loss.item() * len(group)
            seen += len(group)

        if epoch % int(tcfg.get("val_every_epochs", 5)) == 0 and val_items:
            model.eval()
            vs, vn = 0.0, 0
            with torch.no_grad():
                for group in _batches(val_items, 6000, rng):
                    coords, labels, mask = _collate(group, device)
                    logits = model(coords, mask)
                    vs += F.cross_entropy(logits.reshape(-1, NUM_AA), labels.reshape(-1),
                                          ignore_index=-100).item() * len(group)
                    vn += len(group)
            val_loss = vs / max(vn, 1)
            print(f"[train] epoch {epoch} train {tot/max(seen,1):.4f} val {val_loss:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            if val_loss < best:
                best = val_loss
                save(epoch, val_loss, best_so_far=True)

    # Natural exit: record the final state as last.pt but do NOT clobber the
    # best-val checkpoint that model.pt holds.
    save(epoch, float("nan"), best_so_far=False)
    _finish(train_mf, val_mf, out_dir)


def _finish(train_mf, val_mf, out_dir: str) -> None:
    """Audit the training boundary and leave the receipt for the grader."""
    train_mf.assert_within_budget(extra_allowed=val_mf)
    val_mf.assert_within_budget(extra_allowed=train_mf)
    train_mf.write_receipt(os.path.join(out_dir, "manifest_receipt.json"))
