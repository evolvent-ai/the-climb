"""L2 reference rung - MapDiff inference.

STAGE 3 of the method: Monte-Carlo dropout ensembling (paper utils.enable_dropout
+ Prior_Diff.mc_ddim_sample, ensemble_num=50, cut to 25 here for the design wall).

For every chain we run ``ensemble_num`` stochastic guided reverse trajectories -
each one is a full DDIM run of the discrete diffusion in which the mask prior
re-masks and refines the denoiser's most uncertain positions at every step - and
average the fused logits.  The submitted set is then argmax (recovery-optimal)
plus low-temperature samples from the same ensemble posterior (the diversity the
best-of-8 scTM term rewards); the trade-off knob is ``sample.temperature``.
"""
from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import ALPHABET, build_model, enable_dropout   # noqa: E402


def _load_model(ckpt_dir: str, config: dict, device: torch.device):
    path = os.path.join(ckpt_dir, "model.pt")
    if not os.path.isfile(path):
        cands = [p for p in os.listdir(ckpt_dir) if p.endswith((".pt", ".bin", ".safetensors"))]
        if not cands:
            raise FileNotFoundError(f"no checkpoint in {ckpt_dir}")
        path = os.path.join(ckpt_dir, sorted(cands)[0])
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(blob.get("config") or config)
    model.load_state_dict(blob["state_dict"])
    if blob.get("marginal") is not None:
        model.marginal.copy_(blob["marginal"].float())
    model = model.to(device).eval()
    print(f"[design] loaded {path} (tag={blob.get('tag')}, "
          f"steps={blob.get('steps')}, val_recovery={blob.get('val_recovery')})", flush=True)
    return model


def _batches(backbones, token_budget: int, max_batch: int):
    order = sorted(range(len(backbones)), key=lambda i: int(backbones[i]["length"]))
    out, cur, cur_max = [], [], 0
    for i in order:
        L = int(backbones[i]["length"])
        if cur and (max(cur_max, L) * (len(cur) + 1) > token_budget or len(cur) >= max_batch):
            out.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, L)
    if cur:
        out.append(cur)
    return out


def _pack(backbones, group, device):
    lens = [int(backbones[i]["length"]) for i in group]
    L = max(lens)
    coords = torch.zeros(len(group), L, 4, 3)
    mask = torch.zeros(len(group), L)
    for j, i in enumerate(group):
        c = torch.as_tensor(backbones[i]["coords"], dtype=torch.float32)
        n = min(c.shape[0], lens[j])
        coords[j, :n] = c[:n]
        mask[j, :n] = 1.0
    return coords.to(device), mask.to(device), lens


def design(backbones: list[dict], ckpt_dir: str, num_seqs: int, seed: int,
           config: dict) -> dict[str, list[str]]:
    t0 = time.time()
    scfg = (config or {}).get("sample", {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    model = _load_model(ckpt_dir, config, device)
    if bool(scfg.get("mc_dropout", True)):
        enable_dropout(model)                     # STAGE 3: MC-dropout ensembling

    ensemble = int(scfg.get("ensemble_num", 8))
    member_seqs = int(scfg.get("member_seqs", 3))
    stride = int(scfg.get("ddim_stride", 10))
    temperature = float(scfg.get("temperature", 0.12))
    diverse = bool(scfg.get("diverse_trajectory", True))
    amp = bool(scfg.get("amp", True)) and device.type == "cuda"
    budget = float(scfg.get("wall_sec", 16000.0))

    groups = _batches(backbones, int(scfg.get("token_budget", 6000)),
                      int(scfg.get("max_batch", 16)))
    total_res = sum(int(b["length"]) for b in backbones)
    done_res = 0
    out: dict[str, list[str]] = {}

    with torch.no_grad():
        for gi, g in enumerate(groups):
            coords, mask, lens = _pack(backbones, g, device)
            want_members = min(member_seqs, max(0, num_seqs - 1))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                res = model.ensemble_logits(coords, mask, stride=stride,
                                            ensemble=ensemble, diverse=diverse,
                                            return_members=want_members > 0)
            logits, members = res if want_members > 0 else (res, [])
            logits = logits.float()
            best = logits.argmax(-1)
            member_best = [m.float().argmax(-1) for m in members[:want_members]]
            probs = torch.softmax(logits / max(temperature, 1e-3), dim=-1)
            for j, i in enumerate(g):
                L = lens[j]
                cid = backbones[i]["chain_id"]
                # slot 0: argmax of the MC-dropout ensemble mean - recovery-optimal.
                seqs = ["".join(ALPHABET[k] for k in best[j, :L].tolist())]
                seen = set(seqs)
                # next slots: distinct single-trajectory hypotheses (coherent diversity).
                for mb in member_best:
                    if len(seqs) >= num_seqs:
                        break
                    s = "".join(ALPHABET[k] for k in mb[j, :L].tolist())
                    if s not in seen:
                        seqs.append(s)
                        seen.add(s)
                # remaining slots: low-temperature samples from the ensemble posterior.
                if len(seqs) < num_seqs:
                    extra = torch.multinomial(probs[j, :L].clamp_min(1e-9),
                                              num_seqs - len(seqs), replacement=True).t()
                    for row in extra:
                        seqs.append("".join(ALPHABET[k] for k in row.tolist()))
                out[cid] = seqs[:num_seqs]
                done_res += L

            # Keep the design phase inside its wall: if the projected total run
            # overshoots, drop to a single MC sample for the remainder.
            el = time.time() - t0
            if ensemble > 1 and done_res and el * total_res / done_res > 0.85 * budget:
                ensemble = 1
                print(f"[design] projected {el * total_res / done_res:.0f}s > budget; "
                      f"ensemble -> 1", flush=True)
            if gi % 20 == 0:
                print(f"[design] batch {gi+1}/{len(groups)} ({done_res}/{total_res} res, "
                      f"{el:.0f}s)", flush=True)

    print(f"[design] {len(out)} chains x {num_seqs} seqs in {time.time()-t0:.0f}s", flush=True)
    return out
