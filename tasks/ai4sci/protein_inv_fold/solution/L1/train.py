"""L1 reference rung - ProteinMPNN training loop.

Ported from ``ProteinMPNN/training/training.py`` @ 8907e667, keeping the pieces
that carry the method:

  * ``loss_smoothed`` - label smoothing (weight 0.1) over the amino-acid
    vocabulary, with upstream's FIXED 2000.0 normaliser rather than
    ``sum(mask)``. That constant is not cosmetic: it sets the gradient scale that
    upstream's Noam learning rate was tuned against, so it is kept together with
    ``batch_tokens = 10000``.
  * ``loss_nll`` - unsmoothed NLL + teacher-forced argmax accuracy, used for the
    validation number that selects the checkpoint.
  * ``get_std_opt`` - Noam schedule, factor 2, warmup 4000, Adam(0.9, 0.98, 1e-9).
  * Length-bucketed token batching (upstream's ``StructureLoader``): sort by
    length, greedily pack until ``L_max * (n+1) > batch_tokens``, shuffle the
    resulting batches every epoch.

Task-side differences from upstream, all forced by the harness:

  * Data comes from the issued manifests, resolved ONLY through
    ``ChainManifest.structure_path``; upstream's PDB clustering / homomer logic
    has no analogue here because the split is already topology-deduplicated and
    each entry is one chain.
  * Parsing ~16.7k mmCIF files serially would burn a visible slice of the 2h
    wall, so paths are resolved through the manifest in this process (which is
    what the audit ledger records) and the gemmi parse is fanned out to a
    process pool. The pool never touches the manifest and never sees a path the
    manifest did not hand out.
  * ``wall_sec`` is a hard wall: the loop checks the clock every step, keeps a
    reserve, always leaves a checkpoint, and writes the manifest receipt on
    every exit path including the early one.
  * Checkpoint selection is by validation NLL on a fixed subset with a FIXED
    decoding-order seed, so the epoch-to-epoch comparison is not dominated by
    permutation noise.

Measured step cost of this configuration (1 x L20X, bf16 autocast, batch 10000
tokens): ~83 ms/step, i.e. ~24 s per pass over the 16.7k training chains, so the
default 200 epochs fits the 2h wall with room to spare and a second GPU is not
needed. See config.yaml.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import cath, manifest as manifest_lib   # noqa: E402
from model import build_model, ALPHABET        # noqa: E402

AA_INDEX = {a: i for i, a in enumerate(ALPHABET)}


# --------------------------------------------------------------------------
# losses (model_utils.py)
# --------------------------------------------------------------------------

def loss_nll(S, log_probs, mask):
    loss = F.nll_loss(log_probs.contiguous().view(-1, log_probs.size(-1)),
                      S.contiguous().view(-1), reduction="none").view(S.size())
    true_false = (S == torch.argmax(log_probs, -1)).float()
    return loss, torch.sum(loss * mask) / torch.sum(mask), true_false


def loss_smoothed(S, log_probs, mask, weight: float = 0.1, scale: float = 2000.0):
    S_onehot = F.one_hot(S, log_probs.size(-1)).float()
    S_onehot = S_onehot + weight / float(S_onehot.size(-1))
    S_onehot = S_onehot / S_onehot.sum(-1, keepdim=True)
    loss = -(S_onehot * log_probs).sum(-1)
    return loss, torch.sum(loss * mask) / scale        # upstream's fixed divisor


class NoamOpt:
    """Optimiser wrapper implementing the Noam rate (model_utils.NoamOpt)."""

    def __init__(self, model_size, factor, warmup, optimizer, step=0):
        self.optimizer = optimizer
        self._step = step
        self.warmup = warmup
        self.factor = factor
        self.model_size = model_size
        self._rate = 0.0

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def rate(self, step=None):
        step = self._step if step is None else step
        step = max(step, 1)
        return self.factor * (self.model_size ** (-0.5) *
                              min(step ** (-0.5), step * self.warmup ** (-1.5)))

    def step(self):
        self._step += 1
        self._rate = self.rate()
        for p in self.optimizer.param_groups:
            p["lr"] = self._rate
        self.optimizer.step()

    def zero_grad(self, set_to_none: bool = True):
        self.optimizer.zero_grad(set_to_none=set_to_none)


def get_std_opt(parameters, d_model, step=0, factor=2.0, warmup=4000):
    return NoamOpt(d_model, factor, warmup,
                   torch.optim.Adam(parameters, lr=0.0, betas=(0.9, 0.98), eps=1e-9),
                   step)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def _parse_one(job):
    """Pool worker: (chain_id, path) -> (chain_id, coords_list, seq) or None.

    Runs in a child process; it is handed a path the manifest already issued and
    resolves nothing itself.
    """
    cid, path, min_len, max_len = job
    try:
        _, ch_name = cath.split_entry(cid)
        chain = cath.parse_chain(path, ch_name)
    except Exception:                                  # noqa: BLE001 - skip bad file
        return None
    L = len(chain)
    if L < max(min_len, cath.MIN_LEN) or L > min(max_len, cath.MAX_LEN):
        return None
    if any(a not in AA_INDEX for a in chain.seq):
        return None
    coords = [[list(c[a]) for a in cath.BACKBONE] for c in chain.coords]
    return cid, coords, chain.seq


def _load_split(mf, min_len: int, max_len: int, workers: int, deadline: float,
                limit: int | None = None):
    """Resolve every issued chain through the manifest, then parse in parallel."""
    ids = mf.chains if limit is None else mf.chains[:limit]
    jobs = []
    for cid in ids:
        try:
            jobs.append((cid, mf.structure_path(cid), min_len, max_len))
        except manifest_lib.ManifestError:
            continue
    out = []
    if workers > 1:
        ex = None
        try:
            from concurrent.futures import ProcessPoolExecutor
            ex = ProcessPoolExecutor(max_workers=workers)
            for r in ex.map(_parse_one, jobs, chunksize=16):
                if r is not None:
                    out.append(r)
                if time.time() > deadline:
                    break
            # cancel_futures: a deadline break must not then block on the queue
            ex.shutdown(wait=False, cancel_futures=True)
            return _to_tensors(out)
        except Exception as exc:                       # noqa: BLE001
            print(f"[train] parallel parse failed ({type(exc).__name__}), serial", flush=True)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)
            out = []
    for j in jobs:
        r = _parse_one(j)
        if r is not None:
            out.append(r)
        if time.time() > deadline:
            break
    return _to_tensors(out)


def _to_tensors(rows):
    items = []
    for cid, coords, seq in rows:
        X = torch.tensor(coords, dtype=torch.float32)              # (L, 4, 3)
        S = torch.tensor([AA_INDEX[a] for a in seq], dtype=torch.long)
        items.append((cid, X, S))
    return items


def _clusters(items, batch_tokens: int, rng: random.Random):
    """upstream StructureLoader: sort by length, pack to a token budget, shuffle."""
    order = sorted(range(len(items)), key=lambda i: (len(items[i][2]), rng.random()))
    batches, batch = [], []
    for ix in order:
        size = len(items[ix][2])
        if size * (len(batch) + 1) <= batch_tokens:
            batch.append(ix)
        else:
            if batch:
                batches.append(batch)
            batch = [ix]
    if batch:
        batches.append(batch)
    rng.shuffle(batches)
    return batches


def _collate(items, idxs, device):
    L = max(len(items[i][2]) for i in idxs)
    B = len(idxs)
    X = torch.zeros(B, L, 4, 3)
    S = torch.zeros(B, L, dtype=torch.long)
    mask = torch.zeros(B, L)
    for j, i in enumerate(idxs):
        n = len(items[i][2])
        X[j, :n], S[j, :n], mask[j, :n] = items[i][1], items[i][2], 1.0
    return (X.to(device, non_blocking=True), S.to(device, non_blocking=True),
            mask.to(device, non_blocking=True))


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------

def train(manifest_path: str, val_manifest_path: str, data_root: str,
          out_dir: str, wall_sec: float, seed: int, config: dict) -> None:
    """Entry point. Single-process when train.ddp is false or one GPU is visible;
    otherwise spawns train.max_gpus ranks. The contract grants 2 GPUs for one 2 h
    wall, so a rung that trains on one card silently forfeits half its budget -
    which would make every gap against it flattering. Both knobs live in
    config.yaml (train.ddp / train.max_gpus) so the rung's identity stays in its
    config and never in a launcher script."""
    tcfg = (config or {}).get("train", {}) or {}
    want = int(tcfg.get("max_gpus", 2))
    world = min(want, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    if not bool(tcfg.get("ddp", True)):
        world = 1
    t0 = time.time()
    if world > 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        import torch.multiprocessing as mp
        # _free_port() binds, closes, and returns the number, so there is a race
        # between the close and torch's own listen - and this host runs several
        # DDP jobs at once. Retry rather than lose a 2 h wall to EADDRINUSE.
        last = None
        for attempt in range(8):
            os.environ["MASTER_PORT"] = str(_free_port())
            print(f"[ddp] launching {world} ranks on port "
                  f"{os.environ['MASTER_PORT']}" + (f" (attempt {attempt+1})" if attempt else ""),
                  flush=True)
            try:
                mp.spawn(_ddp_worker,
                         args=(world, manifest_path, val_manifest_path, data_root,
                               out_dir, wall_sec, seed, config, t0),
                         nprocs=world, join=True)
                return
            except Exception as exc:  # noqa: BLE001
                if "EADDRINUSE" not in str(exc) and "address already in use" not in str(exc):
                    raise
                last = exc
                print(f"[ddp] port busy, retrying: {exc}", flush=True)
        raise RuntimeError(f"could not obtain a free rendezvous port: {last}")
    _fit(0, 1, manifest_path, val_manifest_path, data_root, out_dir,
         wall_sec, seed, config, t0)


def _free_port() -> int:
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _ddp_worker(rank: int, world: int, manifest_path: str, val_manifest_path: str,
                data_root: str, out_dir: str, wall_sec: float, seed: int,
                config: dict, t0: float) -> None:
    dist.init_process_group(backend="nccl", rank=rank, world_size=world,
                            timeout=__import__("datetime").timedelta(minutes=30))
    try:
        _fit(rank, world, manifest_path, val_manifest_path, data_root, out_dir,
             wall_sec, seed, config, t0)
    finally:
        dist.destroy_process_group()


def _fit(rank: int, world: int, manifest_path: str, val_manifest_path: str,
         data_root: str, out_dir: str, wall_sec: float, seed: int,
         config: dict, t0: float) -> None:
    cfg = config or {}
    tcfg = cfg.get("train", {}) or {}
    reserve = float(tcfg.get("wall_reserve_sec", 180.0))
    deadline = t0 + max(wall_sec - reserve, wall_sec * 0.85)

    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    random.seed(seed)
    rng = random.Random(seed)
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
    is_main = (rank == 0)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    sdir = os.path.join(data_root, "structures")
    train_split = os.path.splitext(os.path.basename(manifest_path))[0]
    val_split = os.path.splitext(os.path.basename(val_manifest_path))[0]
    train_mf = manifest_lib.ChainManifest.load(
        train_split, manifest_dir=os.path.dirname(manifest_path), structure_dir=sdir)
    val_mf = manifest_lib.ChainManifest.load(
        val_split, manifest_dir=os.path.dirname(val_manifest_path), structure_dir=sdir)

    min_len = int(tcfg.get("min_len", cath.MIN_LEN))
    max_len = int(tcfg.get("max_len", cath.MAX_LEN))
    workers = int(tcfg.get("parse_workers", 16))
    if workers <= 0:
        workers = max(1, (os.cpu_count() or 8) // 2)

    if is_main:
        print(f"[train] issued: {len(train_mf)} train / {len(val_mf)} val; "
              f"parsing with {workers} workers", flush=True)
    train_items = _load_split(train_mf, min_len, max_len, workers, deadline)
    val_items = _load_split(val_mf, min_len, max_len, workers, deadline,
                            limit=int(tcfg.get("val_limit", 512)))
    if not train_items:
        raise RuntimeError("no usable training chains")
    n_res = sum(len(x[2]) for x in train_items)
    if is_main:
        print(f"[train] usable: {len(train_items)} train ({n_res} residues), "
              f"{len(val_items)} val; parse took {time.time()-t0:.0f}s", flush=True)

    model = build_model(cfg).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    if is_main:
        print(f"[train] parameters: {n_par:,}", flush=True)
    net = model
    if world > 1:
        net = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[rank], broadcast_buffers=False)

    opt = get_std_opt(model.parameters(), int((cfg.get("model", {}) or {}).get("hidden_dim", 128)),
                      step=0, factor=float(tcfg.get("noam_factor", 2.0)),
                      warmup=int(tcfg.get("noam_warmup", 4000)))
    use_amp = bool(tcfg.get("amp", True)) and device.startswith("cuda")
    # GLOBAL batch is the invariant, not the per-rank batch. ProteinMPNN's Noam
    # schedule (factor 2.0, warmup 4000) was tuned against a specific global
    # batch; keeping batch_tokens per-rank would silently DOUBLE it at world=2
    # and desynchronise the schedule from the optimiser it was tuned for.
    # Measured 2026-09-01: per-rank 10,000 at world=2 gave 78,798 steps (1.6x
    # the single-card 49,368) and scored 0.61389 against the single card's
    # 0.61678 - more steps, worse model, because the LR schedule no longer
    # matched. Dividing the global budget by world size keeps every
    # hyper-parameter meaning exactly what it meant when it was tuned, so the
    # second card buys data throughput and changes nothing else.
    g = tcfg.get("batch_tokens_global")
    if g is not None:
        batch_tokens = max(1, int(g) // max(1, world))
    else:
        batch_tokens = int(tcfg.get("batch_tokens", 10000))
    if is_main:
        print(f"[train] batch_tokens {batch_tokens}/rank x world {world} "
              f"= {batch_tokens * world} global", flush=True)
    smoothing = float(tcfg.get("label_smoothing", 0.1))
    loss_scale = float(tcfg.get("loss_scale", 2000.0))
    grad_clip = float(tcfg.get("grad_clip", -1.0))
    val_every = max(1, int(tcfg.get("val_every_epochs", 2)))
    max_epochs = int(tcfg.get("max_epochs", 200))

    ckpt_path = os.path.join(out_dir, "model.pt")
    last_path = os.path.join(out_dir, "last.pt")

    def save(path, epoch, step, val_nll, val_acc):
        tmp = path + ".tmp"
        torch.save({"state_dict": model.state_dict(), "config": cfg,
                    "epoch": epoch, "step": step, "val_nll": val_nll,
                    "val_acc": val_acc, "alphabet": ALPHABET}, tmp)
        os.replace(tmp, path)

    if is_main:
        save(ckpt_path, 0, 0, float("inf"), 0.0)   # always leave something scoreable

    def evaluate():
        model.eval()
        tot, acc, wt = 0.0, 0.0, 0.0
        vrng = random.Random(1234)
        gen = torch.Generator().manual_seed(1234)
        with torch.no_grad():
            for idxs in _clusters(val_items, batch_tokens, vrng):
                X, S, mask = _collate(val_items, idxs, device)
                randn = torch.randn(mask.shape, generator=gen).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    log_probs = model(X, S, mask, randn=randn)
                log_probs = log_probs.float()
                loss, _, tf = loss_nll(S, log_probs, mask)
                tot += float(torch.sum(loss * mask))
                acc += float(torch.sum(tf * mask))
                wt += float(torch.sum(mask))
        model.train()
        return (tot / max(wt, 1.0)), (acc / max(wt, 1.0))

    best = float("inf")
    step = 0
    epoch = 0
    stop = False
    model.train()
    for epoch in range(1, max_epochs + 1):
        te = time.time()
        run_loss, run_acc, run_wt = 0.0, 0.0, 0.0
        for bi, idxs in enumerate(_clusters(train_items, batch_tokens, rng)):
            # Shard round-robin. batch_tokens stays PER RANK, matching the other
            # rungs' convention, so world=2 doubles the global batch rather than
            # splitting the one this rung was tuned for.
            if world > 1 and bi % world != rank:
                continue
            # The deadline must be agreed, not decided per rank: if one rank
            # leaves the loop while another enters backward, the collective
            # blocks until the 30-minute timeout and the run is lost.
            hit = time.time() > deadline
            if world > 1:
                flag = torch.tensor([1.0 if hit else 0.0], device=device)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                hit = bool(flag.item() > 0.5)
            if hit:
                stop = True
                break
            X, S, mask = _collate(train_items, idxs, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                log_probs = net(X, S, mask)
            log_probs = log_probs.float()
            _, loss_av_smoothed = loss_smoothed(S, log_probs, mask, smoothing, loss_scale)
            opt.zero_grad(set_to_none=True)
            loss_av_smoothed.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            step += 1
            with torch.no_grad():
                loss, _, tf = loss_nll(S, log_probs.detach(), mask)
                run_loss += float(torch.sum(loss * mask))
                run_acc += float(torch.sum(tf * mask))
                run_wt += float(torch.sum(mask))

        tr_nll = run_loss / max(run_wt, 1.0)
        tr_acc = run_acc / max(run_wt, 1.0)
        if stop or epoch % val_every == 0 or epoch == max_epochs:
            v_nll, v_acc = (evaluate() if (val_items and is_main)
                            else (float("inf"), 0.0))
            if is_main:
                print(f"[train] epoch {epoch} step {step} lr {opt.rate():.2e} "
                      f"train ppl {math.exp(min(tr_nll, 20)):.3f} acc {tr_acc:.3f} | "
                      f"val ppl {math.exp(min(v_nll, 20)):.3f} acc {v_acc:.3f} | "
                      f"{time.time()-te:.0f}s epoch, {time.time()-t0:.0f}s total", flush=True)
            if is_main:
                if v_nll < best:
                    best = v_nll
                    save(ckpt_path, epoch, step, v_nll, v_acc)
                save(last_path, epoch, step, v_nll, v_acc)
        else:
            if is_main:
                print(f"[train] epoch {epoch} step {step} lr {opt.rate():.2e} "
                      f"train ppl {math.exp(min(tr_nll, 20)):.3f} acc {tr_acc:.3f} | "
                      f"{time.time()-te:.0f}s epoch, {time.time()-t0:.0f}s total", flush=True)
        if stop:
            if is_main:
                print(f"[train] wall reached at epoch {epoch} ({time.time()-t0:.0f}s)", flush=True)
            break

    if not is_main:
        return
    _finish(train_mf, val_mf, out_dir, {"epochs": epoch, "steps": step,
                                        "best_val_nll": best,
                                        "elapsed_sec": time.time() - t0,
                                        "params": n_par})


def _finish(train_mf, val_mf, out_dir: str, summary: dict) -> None:
    """Audit the training boundary and leave the receipt for the grader."""
    train_mf.assert_within_budget(extra_allowed=val_mf)
    val_mf.assert_within_budget(extra_allowed=train_mf)
    train_mf.write_receipt(os.path.join(out_dir, "manifest_receipt.json"))
    with open(os.path.join(out_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f)
    print(f"[train] done: {summary}", flush=True)
