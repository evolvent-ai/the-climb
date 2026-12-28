"""Reference sampler: iteratively retrained continuous normalizing flow (flow matching).

Shared by the L2 and L3 rungs; the two differ only in config.yaml (network family,
augmentation, tail resampling, batch/learning rate, epochs, ODE steps).

train(out_dir, wall_sec, seed, config)
    Stage 1  Pepper's adaptive grid + helicity weights (vegas.run_pepper_vegas), ~12 min.
    Stage 2  DDP over every visible GPU (torch.multiprocessing.spawn):
             round 1 trains on grid-sampled events weighted against the matrix
             element; every later round trains on the previous flow's own samples
             (the paper's iterative scheme), each round producing the next data set
             and the running efficiency estimate. A round starts only if the
             previous round's duration fits before the wall.
    Writes out_dir/model.pt (weights, helicity probabilities, architecture) and
    out_dir/log.json.

load(ckpt_dir, config) -> FlowSampler
    sample(n_blocks, seed): h ~ p_model per block, y ~ flow, log_q = log p_model(h)
    + log q(y|h) from the exact-divergence RK4 integration. Runs on every visible
    GPU in threads. No matrix element needed.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cnf  # noqa: E402
import vegas  # noqa: E402
from sym import augment, symmetrize_p  # noqa: E402

BLOCK, N_HEL, DIM = cnf.BLOCK, cnf.N_HEL, cnf.DIM
LOG_N_HEL = math.log(N_HEL)


def _cfg(config: dict, section: str) -> dict:
    v = (config or {}).get(section, {}) or {}
    return v if isinstance(v, dict) else {}


def _log(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


# ----------------------------------------------------------------------------- training
def train(out_dir: str, wall_sec: float, seed: int, config: dict) -> None:
    T0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/task_inductor")
    os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/task_triton")
    vcfg = _cfg(config, "vegas")
    n_gpu = torch.cuda.device_count()
    if n_gpu < 1:
        raise RuntimeError("training needs at least one GPU")
    # Stage 1 - the adaptive grid (single GPU; Pepper's optimiser).
    vegas.run_pepper_vegas(out_dir, device_id=0, seed=int(seed), n_iter=int(vcfg.get("n_iter", 15)),
                           batch_size=int(vcfg.get("batch_size", 131072)))
    # Stage 2 - the flow, DDP over all GPUs.
    import socket
    import torch.multiprocessing as mp
    with socket.socket() as sock:                     # a free loopback port for the DDP rendezvous
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(n_gpu, config, out_dir, int(seed), T0, float(wall_sec), port), nprocs=n_gpu, join=True)
    if not os.path.isfile(os.path.join(out_dir, "model.pt")):
        raise RuntimeError("flow training finished without writing model.pt")
    # Clean Pepper/VEGAS training intermediates so ckpt_dir retains only model.pt & log.json.
    for extra in ("pepper_cache", "pepper_logs", "vegas.ini", "vegas.log", "pepper_citations.tex"):
        p = os.path.join(out_dir, extra)
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p, ignore_errors=True)
        elif os.path.lexists(p):
            try:
                os.unlink(p)
            except OSError:
                pass


def _worker(rank: int, world: int, config: dict, out_dir: str, seed: int, T0: float, wall_sec: float,
            port: int) -> None:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from lib.ps.pepper_bridge import MatrixElement

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    if world > 1:
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.manual_seed(seed * 100 + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    mcfg, tcfg, scfg = _cfg(config, "model"), _cfg(config, "train"), _cfg(config, "sample")
    me_cache = tempfile.mkdtemp(prefix=f"me_cache_{rank}_")
    me = MatrixElement(device_id=rank, cache_dir=me_cache, seed=seed * 100 + rank)
    grid, hel = vegas.find_vegas_files(out_dir)
    vm = vegas.VegasMap(grid, device)
    p_v = vegas.helicity_weights(hel, device)
    cdf_v = torch.cumsum(p_v, 0)
    bs = me.bs

    net = cnf.build_model(mcfg).to(device)
    model = DDP(net, device_ids=[rank]) if world > 1 else net
    if bool(tcfg.get("compile", False)):
        model = torch.compile(model)
    opt = torch.optim.AdamW(net.parameters(), lr=float(tcfg.get("lr", 1e-3)), weight_decay=float(tcfg.get("wd", 0.01)))
    n_par = sum(p.numel() for p in net.parameters())
    _log(rank, f"[cfg] arch={mcfg.get('arch', 'mlp')} params={n_par:,} world={world} batch={tcfg.get('batch')} "
               f"lr={tcfg.get('lr')} epochs={tcfg.get('epochs')} first={tcfg.get('epochs_first')} "
               f"augment={tcfg.get('augment', 'none')} w_gamma={tcfg.get('w_gamma', 0)}")

    def all_gather_cat(t):
        if world == 1:
            return t
        outs = [torch.empty_like(t) for _ in range(world)]
        dist.all_gather(outs, t.contiguous())
        return torch.cat(outs)

    def stats(w, label, extra=""):
        wn = w.cpu().numpy()
        from lib.ps.metric import unweighting_efficiency, effective_sample_size_fraction
        d = {"label": label, "n": int(wn.size), "integral": float(wn.mean()), "nonzero": float((wn > 0).mean()),
             "ess_frac": effective_sample_size_fraction(wn), "eps_0001": float(unweighting_efficiency(wn, 1e-3)),
             "eps_001": float(unweighting_efficiency(wn, 1e-2))}
        _log(rank, f"[{label}] N={d['n']:,} integral={d['integral']:.3f} nonzero={d['nonzero']:.3f} "
                   f"ESS={100 * d['ess_frac']:.2f}% eps_0.01={100 * d['eps_001']:.3f}% "
                   f"eps_0.001={100 * d['eps_0001']:.4f}% {extra}")
        return d

    # ---- round-1 data: the adaptive grid as proposal ----------------------------
    @torch.no_grad()
    def gen_vegas(n_events):
        nbatch = max(1, n_events // bs // world)
        ys, ws, hs = [], [], []
        for _ in range(nbatch):
            x = torch.rand(bs, DIM, dtype=torch.float64, device=device)
            u = torch.rand(bs // BLOCK, dtype=torch.float64, device=device)
            hb = torch.searchsorted(cdf_v, u, right=True).clamp_(0, N_HEL - 1)
            y, logj = vm.forward(x)
            g = me.evaluate(y, hb)
            h = hb.repeat_interleave(BLOCK)
            w = g * torch.exp(logj - LOG_N_HEL) / p_v[h]          # g / (256 q),  q = p_v(h)/J
            ys.append(y.float()); ws.append(w); hs.append(h.to(torch.int16))
        return torch.cat(ys), torch.cat(ws), torch.cat(hs)

    @torch.no_grad()
    def gen_flow(p_model, n_events, ode_steps, chunk):
        net.eval()
        nbatch = max(1, n_events // bs // world)
        cdf_m = torch.cumsum(p_model, 0)
        ys, ws, hs = [], [], []
        for _ in range(nbatch):
            u = torch.rand(bs // BLOCK, dtype=torch.float64, device=device)
            hb = torch.searchsorted(cdf_m, u, right=True).clamp_(0, N_HEL - 1)
            h = hb.repeat_interleave(BLOCK)
            y, logq = cnf.sample(net, bs, h, ode_steps, device, chunk)
            g = me.evaluate(y, hb)
            w = g * torch.exp(-logq - LOG_N_HEL) / p_model[h]     # g / (256 q),  q = p_model(h) q(y|h)
            ys.append(y.float()); ws.append(w); hs.append(h.to(torch.int16))
        return torch.cat(ys), torch.cat(ws), torch.cat(hs)

    def p_model_from(w, h):
        h = h.long()
        integ = torch.zeros(N_HEL, dtype=torch.float64, device=device).index_add_(0, h, w)
        if world > 1:
            dist.all_reduce(integ)
        p = integ.clamp_min(0) / integ.clamp_min(0).sum()
        p = symmetrize_p(p, str(tcfg.get("augment", "none")))
        lam = float(tcfg.get("hel_floor", 0.02))
        return (1 - lam) * p + lam / N_HEL

    def train_rounds(y, w, h, epochs, batch):
        batch = max(1, batch // world)
        nz = w > 0
        y, w, h = y[nz], w[nz], h[nz].long()
        wmean = w.mean()
        if world > 1:
            dist.all_reduce(wmean)
            wmean = wmean / world
        wt = (w / wmean).float()
        y = y.double()
        n = y.shape[0]
        gamma = float(tcfg.get("w_gamma", 0.0))
        n_val = int(float(tcfg.get("val_frac", 0.02)) * n)
        perm = torch.randperm(n, device=device)
        val, tr = perm[:n_val], perm[n_val:]
        sel_p = None
        if gamma > 0:                                     # minibatch ∝ w^gamma, weight ∝ w^{1-gamma} (unbiased)
            sel_p = wt[tr].double() ** gamma
            sel_p = sel_p / sel_p.sum()
            wt_tr = (wt[tr].double() / (sel_p * len(tr))).float()
            wt = wt.clone()
            wt[tr] = wt_tr / wt_tr.mean()
        steps_per_epoch = max(1, len(tr) // batch)
        if world > 1:
            t_ = torch.tensor(steps_per_epoch, device=device)
            dist.all_reduce(t_, op=dist.ReduceOp.MIN)
            steps_per_epoch = int(t_)
        aug = str(tcfg.get("augment", "none"))
        clip = float(tcfg.get("grad_clip", 0.0))
        log_every = int(tcfg.get("log_every", 100))
        model.train()
        t0, step = time.perf_counter(), 0
        for ep in range(epochs):
            if sel_p is None:
                trp = tr[torch.randperm(len(tr), device=device)]
            else:
                trp = tr[torch.multinomial(sel_p, steps_per_epoch * batch, replacement=True)]
            for s in range(steps_per_epoch):
                idx = trp[s * batch:(s + 1) * batch]
                yb, hb = augment(y[idx], h[idx], aug)
                zb, _ = cnf.logit_fwd(yb.clamp(0.0, 1.0))
                loss = cnf.fm_loss(model, zb.float(), wt[idx], hb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if clip > 0:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
                opt.step()
                step += 1
            if (ep + 1) % log_every == 0 or ep == epochs - 1:
                _log(rank, f"    ep {ep + 1:4d}/{epochs} step {step:6d} loss={float(loss):.4f} "
                           f"{(time.perf_counter() - t0) / 60:.1f} min")
        net.eval()
        return time.perf_counter() - t0

    # ---- the iterative scheme -------------------------------------------------
    log = {"config": config, "params": n_par, "world": world, "rounds": []}
    y, w, h = gen_vegas(int(tcfg.get("n_first", 10_000_000)))
    base = stats(all_gather_cat(w), "grid")
    log["grid"] = base
    max_rounds = int(tcfg.get("max_rounds", 20))
    first_est = float(tcfg.get("first_round_est_sec", 1500.0))
    margin = float(tcfg.get("round_margin_sec", 120.0))
    epochs_main = int(tcfg.get("epochs", 600))
    train_rate = None          # seconds per (epoch x non-zero training event), measured
    t_gen_last = None          # seconds the flow needs to generate a round's data
    p_model = None
    for k in range(max_rounds):
        elapsed = time.time() - T0
        n_nz = int((w > 0).sum()) * world
        ep = int(tcfg.get("epochs_first", epochs_main)) if k == 0 else epochs_main
        if train_rate is None:
            need = first_est
        else:
            # the next round trains `ep` epochs on this round's data and then generates again;
            # the first round's 1200 epochs on 10M events say nothing about a 600-epoch round on 2M
            need = 1.15 * (train_rate * ep * n_nz + t_gen_last)
        if elapsed + need + margin > wall_sec:
            _log(rank, f"[wall] {elapsed / 60:.1f} min elapsed, next round needs ~{need / 60:.1f} min: stop")
            break
        p_model = p_model_from(w, h)
        _log(rank, f"\n=== round {k + 1}: {ep} epochs on {n_nz:,} non-zero events "
                   f"(p_model min/max {float(p_model.min()):.2e}/{float(p_model.max()):.2e}) ===")
        t_r = time.time()
        t_train = train_rounds(y, w, h, ep, int(tcfg.get("batch", 2 ** 19)))
        train_rate = t_train / max(1, ep * n_nz)
        if rank == 0:
            torch.save({"arch": mcfg, "state": net.state_dict(), "p_model": p_model.cpu(), "round": k + 1,
                        "sample": scfg}, os.path.join(out_dir, "model.pt"))
        t_g = time.time()
        y, w, h = gen_flow(p_model, int(tcfg.get("n_iter", 10_000_000)), int(tcfg.get("ode_steps", 64)),
                           int(tcfg.get("ode_chunk", 65536)))
        t_gen_last = time.time() - t_g
        last_round = time.time() - t_r
        s = stats(all_gather_cat(w), f"round {k + 1}",
                  f"[train {t_train / 60:.1f} min | gen {t_gen_last / 60:.1f} min | total {(time.time() - T0) / 60:.1f} min]")
        s["t_train"], s["t_gen"], s["t_round"], s["elapsed"] = t_train, t_gen_last, last_round, time.time() - T0
        log["rounds"].append(s)
        if rank == 0:
            with open(os.path.join(out_dir, "log.json"), "w") as f:
                json.dump(log, f, indent=1)
        if world > 1:
            dist.barrier()
    if rank == 0 and not os.path.isfile(os.path.join(out_dir, "model.pt")):
        # the wall left no room for even one round: ship the untrained flow with grid helicity weights
        torch.save({"arch": mcfg, "state": net.state_dict(), "p_model": p_v.cpu(), "round": 0, "sample": scfg},
                   os.path.join(out_dir, "model.pt"))
    me.close()
    shutil.rmtree(me_cache, ignore_errors=True)
    if world > 1:
        dist.destroy_process_group()


# ----------------------------------------------------------------------------- sampling
class FlowSampler:
    """One process per visible GPU integrates its share of the blocks (cnf.generate_blocks)."""

    def __init__(self, ckpt_dir: str, config: dict):
        self.ckpt_path = os.path.join(ckpt_dir, "model.pt")
        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)   # validates the file
        cnf.build_model(ck["arch"]).load_state_dict(ck["state"])
        scfg = _cfg(config, "sample")
        self.ode_steps = int(scfg.get("ode_steps", ck.get("sample", {}).get("ode_steps", 64)))
        self.chunk = int(scfg.get("chunk", 65536))
        # step-size control (cnf.sample_adaptive); check_steps 0 = plain fixed-step RK4
        self.check_steps = int(scfg.get("check_steps", 0))
        self.refine_steps = int(scfg.get("refine_steps", 0))
        self.refine_frac = float(scfg.get("refine_frac", 0.01))
        self.refine_abs = float(scfg.get("refine_abs", 0.1))
        if torch.cuda.device_count() < 1:
            raise RuntimeError("sampling needs a GPU")
        self._lp_model = None
        self._lp_log_p = None
        self._lp_device = torch.device("cuda:0")

    def sample(self, n_blocks: int, seed: int):
        return cnf.generate_blocks(self.ckpt_path, int(n_blocks), self.ode_steps, self.chunk, int(seed),
                                   check_steps=self.check_steps, refine_steps=self.refine_steps,
                                   refine_frac=self.refine_frac, refine_abs=self.refine_abs)

    @torch.no_grad()
    def log_prob(self, y, h):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        if self._lp_model is None:
            ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
            model = cnf.build_model(ck["arch"])
            model.load_state_dict(ck["state"])
            self._lp_model = model.to(self._lp_device).eval()
            p = ck["p_model"].double().to(self._lp_device)
            self._lp_log_p = torch.log(p)
        yt = torch.as_tensor(y, dtype=torch.float64, device=self._lp_device)
        ht = torch.as_tensor(h, dtype=torch.long, device=self._lp_device)
        # Bound per-call chunk so the 16x JVP replication stays comfortably in VRAM.
        lp_chunk = min(self.chunk, 4096)
        # Use a tight per-event threshold when adaptive sampling is active (no batch top-k).
        lq_y = cnf.log_prob(
            self._lp_model, yt, ht, self.ode_steps, self._lp_device, lp_chunk,
            check_steps=self.check_steps, refine_steps=self.refine_steps,
            refine_abs=min(self.refine_abs, 0.01) if self.check_steps > 0 else self.refine_abs,
        )
        return (self._lp_log_p[ht] + lq_y).cpu().numpy()


def load(ckpt_dir: str, config: dict):
    return FlowSampler(ckpt_dir, config)
