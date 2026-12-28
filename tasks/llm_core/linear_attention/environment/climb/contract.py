"""Local numerical diagnostic for developing constant-state token mixers.

The authoritative grader independently compares fresh-process forwards and
measures the complete canonical serialized state. This same-process helper
is advisory: its tensor-payload count omits serialization/scalar overhead,
and it cannot detect state hidden on a module or in a filesystem cache.

A mixer is admissible when its training forward equals a segment-recurrent
computation that carries a BOUNDED state between segments:

  1. equivalence  — model.hidden_states_stateful(idx, n_seg) must match
     model.hidden_states(idx) (parallel path) within tolerance;
  2. state bound  — the per-layer carried state at a segment boundary is at
     most B * STATE_CAP_BYTES for batch size B (tensor payload bytes here).

The grading protocol permits dense tensors and primitive list/tuple/dict
trees, plus the pinned FLA Cache adapter. Strings, bytes, integers, keys and
tensor metadata all count toward the batch-normalized B * 512 KiB budget; cycles, unknown objects and
over-depth trees are rejected. Its finite numerical probes are statistical
checks, not a general proof of the contract for arbitrary Python programs.

Local diagnostic CLI (one GPU):

    python -m climb.contract --ckpt <run_dir> --data-bin <tokens.bin> \
        --out contract.json

Mixer-side contract (see mixer.py): forward(x, xl, state=UNSET) — when the
`state` kwarg is passed the mixer must run the stateful path (state=None
means "fresh") and return (o, xl, new_state); without it, the training path
returns (o, xl).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch


class _Unset:
    """Sentinel: `state` kwarg not passed (training/parallel path)."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self):  # pragma: no cover
        return "UNSET"


UNSET = _Unset()

# Per-sequence normalized carried-state budget for each layer.
STATE_CAP_BYTES = 512 * 1024
# Gate mean relative error over all positions. Report the maximum only as a
# diagnostic; finite BF16 probes do not establish an input-independent bound.
MEAN_REL_TOL = 5e-2
N_SEG = 2
CHECK_TOKENS = 2048


def state_nbytes(obj) -> int:
    """Total tensor payload bytes reachable from a state pytree: tensors,
    dicts, lists/tuples/sets, and arbitrary objects' attributes (cache
    classes — fla/transformers Cache variants store their tensors under
    different attribute layouts across versions, so the walk is generic:
    every tensor reachable through containers or `__dict__` counts)."""
    seen: set[int] = set()

    def walk(o, depth: int = 0) -> int:
        if o is None or depth > 8:
            return 0
        if id(o) in seen:
            return 0
        seen.add(id(o))
        if torch.is_tensor(o):
            return o.numel() * o.element_size()
        if isinstance(o, dict):
            return sum(walk(v, depth + 1) for v in o.values())
        if isinstance(o, (list, tuple, set)):
            return sum(walk(v, depth + 1) for v in o)
        if isinstance(o, (str, bytes, int, float, bool, complex)):
            return 0
        total = 0
        d = getattr(o, "__dict__", None)
        if isinstance(d, dict):
            total += walk(d, depth + 1)
        for slot in getattr(type(o), "__slots__", ()) or ():
            try:
                total += walk(getattr(o, slot), depth + 1)
            except AttributeError:
                continue
        return total

    return walk(obj)


@torch.no_grad()
def check_state_contract(model, idx: torch.Tensor, n_seg: int = N_SEG,
                         mean_rel_tol: float = MEAN_REL_TOL,
                         cap_bytes: int = STATE_CAP_BYTES) -> dict:
    """Run both paths on token ids [B, T]; returns the verdict dict."""
    model.eval()
    on_cuda = idx.is_cuda
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_cuda):
        h_full = model.hidden_states(idx)
        h_seg, states = model.hidden_states_stateful(idx, n_seg)
    scale = h_full.float().abs().mean().clamp_min(1e-6)
    diff = (h_full.float() - h_seg.float()).abs()
    mean_rel = (diff.mean() / scale).item()
    max_rel = (diff.max() / scale).item()
    per_layer = [state_nbytes(s) for s in states]
    max_bytes = max(per_layer) if per_layer else 0
    batch_cap = idx.shape[0] * cap_bytes
    ok = math.isfinite(mean_rel) and mean_rel <= mean_rel_tol and max_bytes <= batch_cap
    return {
        "ok": bool(ok),
        "mean_rel_err": round(mean_rel, 6),
        "mean_rel_tol": mean_rel_tol,
        "max_rel_err": round(max_rel, 6),
        "max_layer_state_bytes": int(max_bytes),
        "state_cap_bytes": int(batch_cap),
        "state_cap_bytes_per_layer_per_sequence": int(cap_bytes),
        "batch_size": int(idx.shape[0]),
        "n_seg": int(n_seg),
        "per_layer_state_bytes": [int(b) for b in per_layer],
    }


def _load_model(run_dir: str, device):
    """Rebuild from the checkpoint's own config (n_layer included) against the
    PRESENT climb.mixer; a mixer/state-dict mismatch fails the strict load —
    an honest error, never a silent pass."""
    from .config import TrainConfig
    ck = torch.load(os.path.join(run_dir, "ckpt.pt"),
                    map_location="cpu", weights_only=True)
    cfg = TrainConfig.from_dict(ck["config"])
    os.environ["FLA_TILELANG"] = cfg.fla_tilelang
    from .model import build_model
    torch.manual_seed(cfg.seed)
    model = build_model(cfg.model)
    model.load_state_dict(
        {k.replace("._orig_mod", "").removeprefix("_orig_mod."): v
         for k, v in ck["model"].items()}, strict=True)
    return model.to(device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="run dir containing ckpt.pt")
    ap.add_argument("--data-bin", required=True,
                    help="token .bin supplying the CHECK_TOKENS-token probe input")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _load_model(args.ckpt, device)

    from .data import TokenStream
    stream = TokenStream(args.data_bin)
    span = stream.span(0, CHECK_TOKENS).astype("int64")
    idx = torch.from_numpy(span).view(1, CHECK_TOKENS).to(device)

    verdict = check_state_contract(model, idx)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2)
    print(json.dumps(verdict))
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
