"""Bits-per-byte on a fixed eval slice.

BPB = sum_nll / (ln2 * n_bytes), where n_bytes is the UTF-8 byte count of the
raw eval documents (recorded at data-prep time) and sum_nll covers every token
of the packed stream except global position 0 (windows strided by seq_len with
a +1 lookahead, so each token is predicted exactly once). Byte-normalization
makes the number comparable across tokenizers, so externally trained models
can be scored on the same slice via --hf.

Modes:
  --ckpt DIR   score a trainer checkpoint (ckpt.pt); the optimizer never
               affects scoring — only the saved weights are read
  --hf ID      score a HuggingFace causal LM (tokenizes the raw jsonl itself)
"""
import argparse
from dataclasses import asdict
import json
import math
import os

import numpy as np
import torch

from .config import ModelConfig
from .data import TokenStream, eval_windows, load_meta


@torch.no_grad()
def score_stream(model, stream, seq_len, batch, device, use_amp=True):
    if stream.total < 2:
        raise ValueError("evaluation requires at least one target token")
    nll, ntok = 0.0, 0
    for x, y in eval_windows(stream, seq_len, batch):
        x, y = x.to(device), y.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            s, n = model(x, y)
        expected = int((y >= 0).sum())
        loss = float(s)
        if n != expected or expected <= 0:
            raise ValueError("model target count does not match evaluation window")
        if not math.isfinite(loss) or loss < 0:
            raise ValueError("evaluation NLL must be finite and nonnegative")
        nll += loss
        ntok += expected
    if ntok != stream.total - 1 or not math.isfinite(nll):
        raise ValueError("evaluation did not cover the complete token stream")
    return nll, ntok


class _MemStream:
    """TokenStream-alike over an in-memory numpy array."""

    def __init__(self, arr):
        self.arr = arr
        self.total = len(arr)

    def span(self, a, b):
        return self.arr[a:b]


class _HFWrap(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x, y):
        logits = self.m(input_ids=x).logits.float()
        valid = y >= 0
        nll = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.shape[-1]), y.reshape(-1),
            reduction="sum", ignore_index=-1)
        return nll, valid.sum()


def tokenize_jsonl(jsonl_path, tokenizer, eos_id):
    import gzip
    opener = gzip.open if jsonl_path.endswith(".gz") else open
    ids, n_bytes = [], 0
    with opener(jsonl_path, "rt", encoding="utf-8") as f:
        docs = [json.loads(line)["text"] for line in f]
    n_bytes = sum(len(d.encode("utf-8")) for d in docs)
    enc = tokenizer(docs, add_special_tokens=False)["input_ids"]
    for e in enc:
        ids.extend(e)
        ids.append(eos_id)
    return np.array(ids, dtype=np.int64), n_bytes


def validate_eval_meta(stream, meta):
    if (type(meta.get("n_tokens")) is not int or meta["n_tokens"] < 2
            or meta["n_tokens"] != stream.total):
        raise ValueError("evaluation metadata n_tokens must match the nonempty stream")
    if type(meta.get("n_bytes")) is not int or meta["n_bytes"] <= 0:
        raise ValueError("evaluation n_bytes must be a positive integer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--hf")
    ap.add_argument("--hf-revision", default=None)
    ap.add_argument("--eval-bin", help="pre-tokenized slice (ckpt mode)")
    ap.add_argument("--eval-meta", help="meta json with n_bytes")
    ap.add_argument("--eval-jsonl", help="raw docs (hf mode)")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.ckpt:
        from .model import GPT
        # weights_only=True: the checkpoint is agent-controlled — load it as inert
        # tensors/primitives, never as a pickle program (the eval must be safe to
        # run on a submitted artifact). The trainer saves only tensors + a JSON
        # config dict + an int step, all inside the weights_only allowlist.
        ck = torch.load(os.path.join(args.ckpt, "ckpt.pt"), map_location="cpu", weights_only=True)
        # Checkpoint declarations are untrusted, including non-tensor fields
        # that do not affect state_dict shapes (e.g. seq_len and rope_theta).
        # Only this restored evaluator's frozen defaults select the protocol.
        cfg = ModelConfig()
        declared = ck.get("config", {}).get("model")
        if not isinstance(declared, dict) or declared != asdict(cfg):
            raise ValueError("checkpoint model config differs from frozen evaluation config")
        stream = TokenStream(args.eval_bin)
        meta = load_meta(args.eval_meta)
        validate_eval_meta(stream, meta)
        n_bytes = meta["n_bytes"]
        model = GPT(cfg)
        model.load_state_dict({k.replace("._orig_mod", "").removeprefix("_orig_mod."): v
                               for k, v in ck["model"].items()})
        model.to(device).eval()
        name = f"ckpt:{args.ckpt}"
        seq_len = cfg.seq_len
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.hf, revision=args.hf_revision)
        m = AutoModelForCausalLM.from_pretrained(
            args.hf, revision=args.hf_revision, torch_dtype=torch.bfloat16)
        m.to(device).eval()
        model = _HFWrap(m)
        eos = tok.eos_token_id if tok.eos_token_id is not None else 0
        ids, n_bytes = tokenize_jsonl(args.eval_jsonl, tok, eos)
        stream = _MemStream(ids)
        name = f"hf:{args.hf}"
        seq_len = args.seq_len

    if type(n_bytes) is not int or n_bytes <= 0:
        raise ValueError("evaluation n_bytes must be a positive integer")
    nll, ntok = score_stream(model, stream, seq_len, args.batch, device)
    bpb = nll / (math.log(2) * n_bytes)
    if not math.isfinite(bpb) or bpb < 0:
        raise ValueError("evaluation BPB must be finite and nonnegative")
    rec = {"model": name, "bpb": round(bpb, 5), "nll_sum": nll,
           "n_tokens": ntok, "n_bytes": n_bytes,
           "loss_per_token": round(nll / ntok, 5),
           "bytes_per_token": round(n_bytes / ntok, 4)}
    print(json.dumps(rec))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rec, f, indent=2)


if __name__ == "__main__":
    main()
