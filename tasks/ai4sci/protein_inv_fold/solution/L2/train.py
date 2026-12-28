"""L2 reference rung - MapDiff training, two stages inside one 2 h wall.

    STAGE 1  (~25% of the post-parse wall)  mask-prior pretraining
             BERT-style masked residue prediction on the structure-conditioned
             prior (paper: mask_ipa_pretrain.py + CollatorIPAPretrain).
    STAGE 2  (~75%)                          mask-prior-guided discrete diffusion
             CE(pred_x0) on the denoiser + CE on the prior over the entropy
             re-masked set, the prior warm-started from stage 1 and fine-tuned
             jointly (paper: main.py + trainer/trainer.py + Prior_Diff.forward).

Wall handling: every stage is bounded by an absolute deadline derived from
``wall_sec``; under DDP the stop decision is an all_reduce(MAX) taken by every
rank on every step, so the ranks can never disagree about when to leave the loop
(solution/reference.md: wall-clock-triggered callbacks that only fire on one rank
deadlock NCCL).  A checkpoint is written before training starts and refreshed on
every validation improvement, so the wall can land anywhere.

Structures are read only through ChainManifest.structure_path; the audit and the
receipt are run at the end in the parent process.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import socket
import sys
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import cath, manifest as manifest_lib   # noqa: E402
from model import ALPHABET, NUM_AA, build_model  # noqa: E402

AA_INDEX = {a: i for i, a in enumerate(ALPHABET)}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def _parse_chunk(job):
    """Worker: parse a list of (chain_id, path) into arrays. Never raises."""
    min_len, max_len, items = job
    out = []
    for cid, path in items:
        try:
            _, ch = cath.split_entry(cid)
            chain = cath.parse_chain(path, ch)
        except Exception:                                    # noqa: BLE001
            continue
        n = len(chain)
        if n < max(min_len, cath.MIN_LEN) or n > min(max_len, cath.MAX_LEN):
            continue
        try:
            coords = np.asarray([[c[a] for a in cath.BACKBONE] for c in chain.coords],
                                dtype=np.float32)
            labels = np.asarray([AA_INDEX[a] for a in chain.seq], dtype=np.int64)
        except KeyError:
            continue
        if not np.isfinite(coords).all():
            continue
        out.append((cid, coords, labels))
    return out


def _resolve(mf, limit: int | None):
    ids = mf.chains if not limit else mf.chains[:limit]
    pairs = []
    for cid in ids:
        try:
            pairs.append((cid, mf.structure_path(cid)))
        except manifest_lib.ManifestError:
            continue
    return pairs


def _parse_all(pairs, min_len, max_len, workers, deadline, tag=""):
    """Parse in a process pool, abandoning the tail if the deadline arrives."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    chunks = [pairs[i:i + 64] for i in range(0, len(pairs), 64)]
    items = []
    if not chunks:
        return items
    workers = max(1, min(workers, len(chunks)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_parse_chunk, (min_len, max_len, c)) for c in chunks]
        done = 0
        for fut in as_completed(futs):
            items.extend(fut.result())
            done += 1
            if time.time() > deadline:
                print(f"[data] {tag} parse deadline hit at {done}/{len(chunks)} chunks",
                      flush=True)
                for f in futs:
                    f.cancel()
                break
    print(f"[data] {tag}: {len(items)} usable chains from {len(pairs)} issued", flush=True)
    return items


def _marginal(items) -> torch.Tensor:
    counts = np.zeros(NUM_AA, dtype=np.float64)
    for _, _, lab in items:
        counts += np.bincount(lab, minlength=NUM_AA)
    if counts.sum() <= 0:
        return torch.full((NUM_AA,), 1.0 / NUM_AA)
    return torch.tensor(counts / counts.sum(), dtype=torch.float32)


def _batches(items, batch_tokens: int, rng: random.Random, max_batch: int = 64):
    order = sorted(range(len(items)), key=lambda i: (len(items[i][2]), i))
    groups, cur, cur_max = [], [], 0
    for i in order:
        L = len(items[i][2])
        if cur and (max(cur_max, L) * (len(cur) + 1) > batch_tokens or len(cur) >= max_batch):
            groups.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        groups.append(cur)
    rng.shuffle(groups)
    return groups


def _collate(items, group, device):
    L = max(len(items[i][2]) for i in group)
    B = len(group)
    coords = torch.zeros(B, L, 4, 3)
    labels = torch.zeros(B, L, dtype=torch.long)
    mask = torch.zeros(B, L)
    for j, i in enumerate(group):
        _, c, y = items[i]
        n = len(y)
        coords[j, :n] = torch.from_numpy(c)
        labels[j, :n] = torch.from_numpy(y)
        mask[j, :n] = 1.0
    return (coords.to(device, non_blocking=True), labels.to(device, non_blocking=True),
            mask.to(device, non_blocking=True))


# ---------------------------------------------------------------------------
# schedule helpers
# ---------------------------------------------------------------------------

def _lr_at(base: float, step: int, warmup: int, progress: float, floor: float) -> float:
    warm = min(1.0, (step + 1) / max(1, warmup))
    prog = min(1.0, max(0.0, progress))
    cos = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return base * warm * cos


def _set_lr(opt, lr: float) -> None:
    for g in opt.param_groups:
        g["lr"] = lr * g.get("lr_mult", 1.0)


def _should_stop(deadline: float, world: int, device) -> bool:
    flag = torch.tensor([1.0 if time.time() >= deadline else 0.0], device=device)
    if world > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item() > 0.5)


# ---------------------------------------------------------------------------
# the fit loop (one rank)
# ---------------------------------------------------------------------------

def _fit(rank: int, world: int, payload_path: str, out_dir: str, wall_sec: float,
         seed: int, config: dict, t0: float) -> None:
    tcfg = (config or {}).get("train", {})
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    rng = random.Random(seed)                 # identical batch order on every rank

    blob = torch.load(payload_path, map_location="cpu", weights_only=False)
    train_items, val_items = blob["train"], blob["val"]
    marginal = blob["marginal"]

    model = build_model(config).to(device)
    model.marginal.copy_(marginal.to(device))
    if rank == 0:
        n_par = sum(p.numel() for p in model.parameters())
        n_den = sum(p.numel() for p in model.denoiser.parameters())
        n_pri = sum(p.numel() for p in model.prior.parameters())
        print(f"[model] params total {n_par:,} (denoiser {n_den:,} / prior {n_pri:,}); "
              f"T={model.timesteps}", flush=True)

    net = model
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[rank] if device.type == "cuda" else None,
            find_unused_parameters=True, broadcast_buffers=False)

    amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp)
    batch_tokens = int(tcfg.get("batch_tokens", 8000))
    clip = float(tcfg.get("grad_clip", 1.0))
    ckpt_path = os.path.join(out_dir, "model.pt")

    def save(tag: str, extra: dict) -> None:
        if rank != 0:
            return
        core = net.module if world > 1 else net
        payload = {"state_dict": core.state_dict(), "config": config,
                   "marginal": marginal, "tag": tag}
        payload.update(extra)
        tmp = ckpt_path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, ckpt_path)

    save("init", {"stage": 0})

    # ---- wall budget ------------------------------------------------------
    hard = t0 + wall_sec * float(tcfg.get("wall_frac", 0.94))
    reserve = float(tcfg.get("save_reserve_sec", 45.0))
    hard -= reserve
    # No floor: if parsing already ate the wall, every stage must stop at its
    # first check rather than run past the hard deadline.
    remaining = max(0.0, hard - time.time())
    pre_frac = float(tcfg.get("pretrain_frac", 0.25))
    pre_deadline = time.time() + remaining * pre_frac
    if rank == 0:
        print(f"[wall] {remaining:.0f}s of training left: "
              f"{remaining * pre_frac:.0f}s stage-1 / {remaining * (1 - pre_frac):.0f}s stage-2",
              flush=True)

    # ---- STAGE 1: mask-prior pretraining ----------------------------------
    prior_params = list(model.prior.parameters())
    opt1 = torch.optim.AdamW(prior_params, lr=float(tcfg.get("pretrain_lr", 5e-4)),
                             betas=(0.9, 0.98), weight_decay=float(tcfg.get("weight_decay", 0.0)))
    base_lr1 = float(tcfg.get("pretrain_lr", 5e-4))
    warmup = int(tcfg.get("warmup_steps", 200))
    floor = float(tcfg.get("lr_floor", 0.05))
    # The stop flag is an all_reduce(MAX) taken by EVERY rank on EVERY step: a
    # step costs ~1e5x more than the collective, and checking less often means a
    # slow batch can carry the run past the hard wall (= score 0).
    check_every = max(1, int(tcfg.get("stop_check_every", 1)))
    stage1_start = time.time()
    stage1_span = max(1.0, pre_deadline - stage1_start)
    step = 0
    stop = False
    epoch = 0
    while not stop:
        epoch += 1
        groups = _batches(train_items, batch_tokens, rng)
        groups = groups[rank::world][: len(groups) // world] if world > 1 else groups
        if not groups:                      # would spin without ever taking a step
            raise RuntimeError("empty batch shard: too few chains for this world size")
        run_loss, run_acc, n = 0.0, 0.0, 0
        for g in groups:
            _set_lr(opt1, _lr_at(base_lr1, step, warmup,
                                 (time.time() - stage1_start) / stage1_span, floor))
            coords, labels, mask = _collate(train_items, g, device)
            with autocast:
                loss, acc = net(coords, mask, labels, mode="pretrain")
            opt1.zero_grad(set_to_none=True)
            loss.float().backward()
            torch.nn.utils.clip_grad_norm_(prior_params, clip)
            opt1.step()
            run_loss += float(loss); run_acc += float(acc); n += 1
            step += 1
            if step % check_every == 0 and _should_stop(pre_deadline, world, device):
                stop = True
                break
        if rank == 0 and n:
            print(f"[stage1] epoch {epoch} step {step} loss {run_loss/n:.4f} "
                  f"masked-acc {run_acc/n:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if rank == 0:
        va = _val_pretrain(model, val_items, device, autocast, batch_tokens)
        print(f"[stage1] done: {step} steps, val masked-acc {va:.4f}", flush=True)
        save("pretrain", {"stage": 1, "steps": step, "val_masked_acc": va})
    if world > 1:
        dist.barrier()

    # ---- STAGE 2: mask-prior-guided discrete diffusion ---------------------
    groups_g = [{"params": list(model.denoiser.parameters()), "lr_mult": 1.0},
                {"params": prior_params, "lr_mult": float(tcfg.get("prior_lr_mult", 1.0))}]
    opt2 = torch.optim.AdamW(groups_g, lr=float(tcfg.get("lr", 5e-4)), betas=(0.9, 0.98),
                             weight_decay=float(tcfg.get("weight_decay", 0.0)))
    base_lr2 = float(tcfg.get("lr", 5e-4))
    mask_w = float(tcfg.get("mask_loss_weight", 1.0))
    stage2_start = time.time()
    stage2_span = max(1.0, hard - stage2_start)
    val_every = float(tcfg.get("val_every_sec", 420.0))
    next_val = stage2_start + val_every
    best = -1.0
    step2 = 0
    stop = False
    epoch = 0
    while not stop:
        epoch += 1
        groups = _batches(train_items, batch_tokens, rng)
        groups = groups[rank::world][: len(groups) // world] if world > 1 else groups
        if not groups:
            raise RuntimeError("empty batch shard: too few chains for this world size")
        rb, rm, ra, n = 0.0, 0.0, 0.0, 0
        for g in groups:
            _set_lr(opt2, _lr_at(base_lr2, step2, warmup,
                                 (time.time() - stage2_start) / stage2_span, floor))
            coords, labels, mask = _collate(train_items, g, device)
            with autocast:
                base_loss, mask_loss, acc = net(coords, mask, labels, mode="diffusion")
                loss = base_loss + mask_w * mask_loss
            opt2.zero_grad(set_to_none=True)
            loss.float().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt2.step()
            rb += float(base_loss); rm += float(mask_loss); ra += float(acc); n += 1
            step2 += 1
            if step2 % check_every == 0 and _should_stop(hard, world, device):
                stop = True
                break
        if rank == 0 and n:
            print(f"[stage2] epoch {epoch} step {step2} base {rb/n:.4f} mask {rm/n:.4f} "
                  f"x0-acc {ra/n:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if rank == 0 and (time.time() > next_val or stop):
            next_val = time.time() + val_every
            rec = _val_recovery(model, val_items, device, autocast, config)
            print(f"[stage2] val recovery {rec:.4f} (best {max(best, rec):.4f})", flush=True)
            if rec >= best:
                best = rec
                save("best", {"stage": 2, "steps": step2, "val_recovery": rec,
                              "epoch": epoch})
        if world > 1 and not stop:
            stop = _should_stop(hard, world, device)
    if rank == 0:
        rec = _val_recovery(model, val_items, device, autocast, config)
        print(f"[stage2] final val recovery {rec:.4f} (best {best:.4f})", flush=True)
        if rec >= best or best < 0:
            save("final", {"stage": 2, "steps": step2, "val_recovery": rec})
        print(f"[done] {step} pretrain + {step2} diffusion steps in "
              f"{time.time()-t0:.0f}s", flush=True)
    if world > 1:
        dist.barrier()


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def _val_pretrain(model, val_items, device, autocast, batch_tokens) -> float:
    if not val_items:
        return 0.0
    model.eval()
    rng = random.Random(0)
    tot, n = 0.0, 0
    for g in _batches(val_items, batch_tokens, rng)[:12]:
        coords, labels, mask = _collate(val_items, g, device)
        with autocast:
            _, acc = model.pretrain_loss(coords, mask, labels)
        tot += float(acc); n += 1
    model.train()
    return tot / max(n, 1)


@torch.no_grad()
def _val_recovery(model, val_items, device, autocast, config) -> float:
    """Recovery of the full guided reverse process on a small val subset -
    the selection signal that actually matches the task metric."""
    if not val_items:
        return 0.0
    scfg = (config or {}).get("sample", {})
    vcfg = (config or {}).get("train", {})
    n_chains = int(vcfg.get("val_sample_chains", 48))
    stride = int(vcfg.get("val_ddim_stride", scfg.get("ddim_stride", 10)))
    ens = int(vcfg.get("val_ensemble", 1))
    model.eval()
    rng = random.Random(1234)
    pick = list(range(len(val_items)))
    rng.shuffle(pick)
    pick = pick[:n_chains]
    subset = [val_items[i] for i in pick]
    hits, tot = 0, 0
    for g in _batches(subset, 4000, random.Random(0)):
        coords, labels, mask = _collate(subset, g, device)
        with autocast:
            logits = model.ensemble_logits(coords, mask, stride=stride, ensemble=ens)
        pred = logits.float().argmax(-1)
        sel = mask > 0.5
        hits += int((pred[sel] == labels[sel]).sum())
        tot += int(sel.sum())
    model.train()
    return hits / max(tot, 1)


# ---------------------------------------------------------------------------
# DDP plumbing
# ---------------------------------------------------------------------------

def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _ddp_worker(rank: int, world: int, payload_path: str, out_dir: str, wall_sec: float,
                seed: int, config: dict, t0: float, backend: str) -> None:
    dist.init_process_group(backend=backend, rank=rank, world_size=world,
                            timeout=__import__("datetime").timedelta(minutes=30))
    try:
        _fit(rank, world, payload_path, out_dir, wall_sec, seed, config, t0)
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def train(manifest_path: str, val_manifest_path: str, data_root: str, out_dir: str,
          wall_sec: float, seed: int, config: dict) -> None:
    t0 = time.time()
    tcfg = (config or {}).get("train", {})
    os.makedirs(out_dir, exist_ok=True)
    random.seed(seed)

    mdir = os.path.dirname(os.path.abspath(manifest_path))
    sdir = os.path.join(data_root, "structures")
    tr_split = os.path.splitext(os.path.basename(manifest_path))[0]
    va_split = os.path.splitext(os.path.basename(val_manifest_path))[0]
    train_mf = manifest_lib.ChainManifest.load(tr_split, manifest_dir=mdir, structure_dir=sdir)
    val_mf = manifest_lib.ChainManifest.load(va_split, manifest_dir=mdir, structure_dir=sdir)
    print(f"[data] issued {len(train_mf)} train / {len(val_mf)} val chains", flush=True)

    min_len = int(tcfg.get("min_len", cath.MIN_LEN))
    max_len = int(tcfg.get("max_len", cath.MAX_LEN))
    workers = int(tcfg.get("parse_workers", 0)) or max(1, min(32, (os.cpu_count() or 8)))
    parse_deadline = t0 + wall_sec * float(tcfg.get("parse_frac_cap", 0.18))

    train_pairs = _resolve(train_mf, int(tcfg.get("max_train_chains", 0)))
    val_pairs = _resolve(val_mf, int(tcfg.get("val_chains", 400)))
    val_items = _parse_all(val_pairs, min_len, max_len, workers,
                           min(parse_deadline, t0 + wall_sec * 0.05), tag="val")
    train_items = _parse_all(train_pairs, min_len, max_len, workers, parse_deadline,
                             tag="train")
    if not train_items:
        raise RuntimeError("no usable training chains")
    print(f"[data] parsed in {time.time()-t0:.0f}s", flush=True)

    payload_dir = tempfile.mkdtemp(prefix="mapdiff_data_")
    payload_path = os.path.join(payload_dir, "dataset.pt")
    torch.save({"train": train_items, "val": val_items,
                "marginal": _marginal(train_items)}, payload_path)

    want = int(tcfg.get("max_gpus", 2))
    world = min(want, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    if not bool(tcfg.get("ddp", True)):
        world = 1
    try:
        if world > 1:
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ["MASTER_PORT"] = str(_free_port())
            print(f"[ddp] launching {world} ranks", flush=True)
            import torch.multiprocessing as mp
            mp.spawn(_ddp_worker,
                     args=(world, payload_path, out_dir, wall_sec, seed, config, t0, "nccl"),
                     nprocs=world, join=True)
        else:
            _fit(0, 1, payload_path, out_dir, wall_sec, seed, config, t0)
    except Exception as exc:                                  # noqa: BLE001
        # A DDP launch failure must not cost the whole run: fall back to one rank
        # with whatever wall is left, provided nothing was checkpointed past init.
        print(f"[train] parallel launch failed ({type(exc).__name__}: {exc})", flush=True)
        if world > 1 and time.time() - t0 < wall_sec * 0.8:
            print("[train] falling back to single-process training", flush=True)
            _fit(0, 1, payload_path, out_dir, wall_sec, seed, config, t0)
        else:
            raise
    finally:
        shutil.rmtree(payload_dir, ignore_errors=True)

    if not os.path.isfile(os.path.join(out_dir, "model.pt")):
        raise RuntimeError("training left no checkpoint")
    train_mf.assert_within_budget(extra_allowed=val_mf)
    val_mf.assert_within_budget(extra_allowed=train_mf)
    train_mf.write_receipt(os.path.join(out_dir, "manifest_receipt.json"))
    print(f"[train] finished in {time.time()-t0:.0f}s (wall {wall_sec:.0f}s)", flush=True)
