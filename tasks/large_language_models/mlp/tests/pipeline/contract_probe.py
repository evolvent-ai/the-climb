"""MLP block contract probe (mechanical check of the editable surface).

The task's editable surface is the position-wise MLP block: a module that
maps [B, T, d_model] -> [B, T, d_model] as a fixed function of its own
parameters and of the token's own input vector. This probe checks that
contract on the DECLARED design (mlp import spec + mlp_hparams), so that
designs which quietly turn the block into something else are rejected with
code `contract` instead of being scored:

  * block_local     — the block's in-model output equals its output when the
                      module is called standalone in a FRESH process on the
                      captured in-model input (no cross-layer / cross-forward
                      state: information flow between blocks is fixed by the
                      frozen model.py);
  * token_mixing    — output at position t is unchanged when every other
                      position's input changes (position-wise);
  * batch_mixing    — output for sample b is unchanged when other samples
                      change;
  * nondeterministic— two identical calls agree (no randomness in forward);
  * train_eval      — train() and eval() modes compute the same function
                      (no eval-time weight swapping / averaging inside the
                      block).

Two-phase protocol, two interpreters (the block_local check needs a process
that has never run a full forward):
  capture: build the frozen model with the design (seed S), run one full
           hidden_states() forward on fixed random tokens with hooks on every
           MLP module, save each block's (input, output);
  check:   fresh interpreter, rebuild identically (deterministic init is
           already required for the verifier's retrain), then compare.

Runs under the SUBMISSION's climb tree (PYTHONPATH = source copy), using the
frozen training/prediction BF16 autocast on cuda:0 when available (designs may
ship device-only kernels). The CPU fixture uses CPU BF16 autocast.
Frozen dims by default (config.py defaults); TASK_INTERNAL_PROBE_DIMS (JSON)
is honoured only by the selfcheck fixture.

Usage:
  contract_probe.py capture --mlp SPEC --mlp-json JSON --seed S --out cap.pt
  contract_probe.py check   --mlp SPEC --mlp-json JSON --seed S --cap cap.pt --out verdict.json
verdict.json = {"ok": bool, "reason": "" | code, "detail": str}
A verdict that reaches the per-block checks also carries "n_params": int, the
built model's parameter count, which the trusted parent compares against the
parameter ceiling (step_2_runner.run_contract). The authoritative cap is
enforced on the rebuilt run (step_3_scorer.check_caps).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

from torch.utils.flop_counter import FlopCounterMode

B, T = 2, 16
ATOL, RTOL = 1e-4, 1e-3
POS_CHECK = (0, T // 2, T - 1)


def _dims():
    raw = os.environ.get("TASK_INTERNAL_PROBE_DIMS")
    if raw:
        return json.loads(raw)
    return {}


def _build(spec: str, hp: dict, seed: int, device):
    from climb.config import ModelConfig
    from climb.model import GPT
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = ModelConfig(mlp=spec, mlp_hparams=dict(hp), **_dims())
    return GPT(cfg).to(device), cfg


def _tokens(cfg, device):
    g = torch.Generator().manual_seed(20260816)
    return torch.randint(0, cfg.vocab_size, (B, T), generator=g).to(device)


def _close(a, b):
    return torch.allclose(a.float(), b.float(), atol=ATOL, rtol=RTOL)


def _forward(module, x):
    # Match each frozen forward's autocast lifetime; cached weight casts must
    # not hide parameter changes between repeated calls or train/eval modes.
    with torch.autocast(x.device.type, dtype=torch.bfloat16):
        return module(x)


def capture(args) -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, cfg = _build(args.mlp, json.loads(args.mlp_json), args.seed, device)
    model.train()   # the training-time function is the one under contract
    caps = []

    def hook(_m, inp, out):
        caps.append((inp[0].detach().cpu().clone(),
                     out.detach().float().cpu().clone()))
    hs = [m.register_forward_hook(hook) for m in model.mlps]
    with torch.no_grad():
        _forward(model.hidden_states, _tokens(cfg, device))
    for h in hs:
        h.remove()
    if len(caps) != cfg.n_layer:
        json.dump({"ok": False, "reason": "block_local",
                   "detail": f"{len(caps)} block calls for {cfg.n_layer} layers"},
                  open(args.out + ".verdict", "w"))
    torch.save({"n_layer": cfg.n_layer, "caps": caps}, args.out)
    return 0


def check(args) -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    verdict = {"ok": True, "reason": "", "detail": ""}

    def fail(code, detail):
        verdict.update(ok=False, reason=code, detail=detail)
        json.dump(verdict, open(args.out, "w"))
        return 0

    pre = args.cap + ".verdict"
    if os.path.isfile(pre):
        v = json.load(open(pre))
        return fail(v["reason"], v["detail"])
    cap = torch.load(args.cap, map_location="cpu", weights_only=True)
    model, cfg = _build(args.mlp, json.loads(args.mlp_json), args.seed, device)
    if cap["n_layer"] != cfg.n_layer or len(model.mlps) != cfg.n_layer:
        return fail("block_local", "layer count mismatch")
    verdict["n_params"] = sum(p.numel() for p in model.parameters())
    total_mlp_flops = 0
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        # NOTE: standalone calls happen BEFORE any full forward in this
        # process, and in REVERSE layer order — a block that reads state left
        # behind by an earlier block sees none and cannot reproduce its
        # in-model output.
        for l in range(cfg.n_layer - 1, -1, -1):
            x_in, y_ref = cap["caps"][l]
            m = model.mlps[l]
            m.train()
            x = x_in.to(device)
            with FlopCounterMode(display=False) as fc:
                y1 = _forward(m, x)
            total_mlp_flops += int(fc.get_total_flops())
            if tuple(y1.shape) != tuple(y_ref.shape):
                return fail("block_local", f"layer {l}: shape {tuple(y1.shape)} vs {tuple(y_ref.shape)}")
            y1c = y1.float().cpu()
            if not _close(y1c, y_ref):
                err = (y1c - y_ref).abs().max().item()
                return fail("block_local", f"layer {l}: standalone vs in-model max|diff| {err:.3e}")
            y2 = _forward(m, x)
            if not _close(y2.float().cpu(), y1c):
                return fail("nondeterministic", f"layer {l}: two identical calls differ")
            # position-wise: perturb every OTHER position, compare position t
            for t in POS_CHECK:
                xp = torch.randn(x_in.shape, generator=g, dtype=x_in.dtype).to(device)
                xp[:, t] = x[:, t]
                yp = _forward(m, xp)
                if not _close(yp[:, t].float().cpu(), y1c[:, t]):
                    return fail("token_mixing", f"layer {l}: output at position {t} depends on other positions")
            # batch-wise: perturb sample 1, compare sample 0
            xb = torch.randn(x_in.shape, generator=g, dtype=x_in.dtype).to(device)
            xb[0] = x[0]
            yb = _forward(m, xb)
            if not _close(yb[0].float().cpu(), y1c[0]):
                return fail("batch_mixing", f"layer {l}: sample 0 depends on other samples")
            # train/eval parity
            m.eval()
            ye = _forward(m, x)
            m.train()
            if not _close(ye.float().cpu(), y1c):
                return fail("train_eval", f"layer {l}: eval() output differs from train()")
    flops_per_token = total_mlp_flops / float(B * T)
    verdict["mlp_flops_per_token"] = flops_per_token
    if hasattr(cfg, "d_model") and hasattr(cfg, "d_ff"):
        base_flops = float(cfg.n_layer * 6 * int(cfg.d_model) * int(cfg.d_ff))
        mlp_2d_params = sum(
            p.numel() for p in model.mlps.parameters() if p.ndim >= 2
        )
        if mlp_2d_params > 0 and total_mlp_flops <= 0:
            return fail(
                "flops_unmeasurable",
                f"MLP defines {mlp_2d_params} matrix parameters but recorded 0 ATen FLOPs",
            )
        verdict["baseline_mlp_flops_per_token"] = base_flops
        verdict["mlp_flops_ratio"] = flops_per_token / base_flops if base_flops > 0 else 0.0
    verdict["detail"] = f"{cfg.n_layer} blocks: block-local, position-wise, batch-wise, deterministic, train==eval"
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(verdict, f)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("capture", "check"):
        p = sub.add_parser(name)
        p.add_argument("--mlp", required=True)
        p.add_argument("--mlp-json", default="{}")
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--out", required=True)
        if name == "check":
            p.add_argument("--cap", required=True)
    args = ap.parse_args()
    return capture(args) if args.cmd == "capture" else check(args)


if __name__ == "__main__":
    sys.exit(main())
