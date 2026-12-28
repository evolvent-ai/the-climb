"""Trusted deployment evaluator. The frozen loop and RNG are unchanged;
only draft hooks cross the bounded candidate RPC boundary. No candidate module
is imported by this process. Domain metrics are computed here.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'_handout'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer

from deepspec import recipe
from deepspec.data import encode_chat_messages
from deepspec.eval.base_evaluator import (
    assert_no_final_target_layer,
    generate_decoding_sample,
    load_prompts,
    resolve_stop_token_ids,
)
from deepspec.eval.harness_sampler import ShapeContractError
from deepspec.utils import init_dist, seed_all
from checkpoint_contract import CheckpointError, normalize_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--package", default="draft_algo")
    p.add_argument("--source", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompts-dir", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--target", default=recipe.TARGET_MODEL)
    p.add_argument("--seed", type=int, default=recipe.EVAL_SEED)
    p.add_argument("--temperature", type=float, default=recipe.EVAL_TEMPERATURE)
    p.add_argument("--max-new-tokens", type=int, default=recipe.EVAL_MAX_NEW_TOKENS)
    p.add_argument("--benchmarks", default=",".join(recipe.EVAL_BENCHMARKS))
    p.add_argument("--max-prompts", type=int, default=None, help="PROBE ONLY: cap prompts per benchmark")
    return p.parse_args()


def _unused_checkpoint_keys(ckpt_dir, model):
    """Tensors in the checkpoint the model has no home for: from_pretrained drops
    them silently and the score would be plausible-but-wrong (measured: a
    conv-trained drafter scored without its conv = tau 1.62, no error)."""
    import glob
    from safetensors.torch import load_file
    keys = set()
    for shard in sorted(glob.glob(os.path.join(str(ckpt_dir), "*.safetensors"))):
        keys.update(load_file(shard).keys())
    return sorted(keys - set(model.state_dict().keys()))


def _file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reduce_sum(device, values):
    t = torch.tensor(values, dtype=torch.int64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def _reduce_float(device, values):
    t = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()


def _bind_evaluator_lifetime(parent_pid):
    """Torch's default parent-death SIGINT may wait for a blocked CUDA call."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "cannot bind evaluator worker lifetime")
    if os.getppid() != parent_pid:
        raise RuntimeError("evaluator exited before its worker was bound")


def run(local_rank, args, parent_pid):
    _bind_evaluator_lifetime(parent_pid)
    proxy = None
    try:
        device, rank, world = init_dist(local_rank)
        from draft_proxy import DraftProxy

        target = (AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16, attn_implementation="sdpa")
                  .to(device=device).eval())
        tokenizer = AutoTokenizer.from_pretrained(args.target)
        gamma, rejection = None, None
        try:
            proxy = DraftProxy(args.source, args.ckpt, device)
            gamma = proxy.gamma
        except ShapeContractError as exc:
            rejection = f"shape_contract: {exc}"
        # No rank may enter prompt collectives while another rejected ready.
        if _reduce_sum(device, [1 if rejection else 0])[0]:
            rejection = rejection or "shape_contract (other rank)"
        vocab_size = int(target.config.vocab_size)
        stop_token_ids = resolve_stop_token_ids(target, tokenizer)

        benchmarks = [b for b in args.benchmarks.split(",") if b]
        rows = []
        t_all = time.time()
        tot_propose, tot_verify = 0.0, 0.0
        for bench in ([] if rejection else benchmarks):
            path = Path(args.prompts_dir) / f"{bench}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(str(path))
            prompts = load_prompts(path)
            if args.max_prompts is not None:
                prompts = prompts[: int(args.max_prompts)]
            seed_all(int(args.seed))
            n_local, prop_cnt, acc_sum, prop_sum = 0, 0, 0, 0
            prop_at = [0] * gamma
            acc_at = [0] * gamma
            p_s, v_s = 0.0, 0.0
            try:
                for idx in range(rank, len(prompts), world):
                    seed_all(int(args.seed) + idx)
                    messages = [{"role": "user", "content": prompts[idx]["turns"][0]}]
                    input_ids = encode_chat_messages(tokenizer, messages, add_generation_prompt=True,
                                                     enable_thinking=False).to(device)
                    r = generate_decoding_sample(
                        target_model=target, input_ids=input_ids, max_new_tokens=int(args.max_new_tokens),
                        max_proposal_tokens=gamma, temperature=float(args.temperature),
                        stop_token_ids=stop_token_ids, vocab_size=vocab_size,
                        init_context=proxy.init_context,
                        propose=lambda **kw: proxy.propose(temperature=float(args.temperature), **kw),
                        update=proxy.update,
                    )
                    n_local += 1
                    p_s += r.propose_s
                    v_s += r.verify_s
                    for al, pl, adl in zip(r.acceptance_lengths, r.proposal_lengths, r.accepted_draft_lengths):
                        prop_cnt += 1
                        acc_sum += int(al)
                        prop_sum += int(pl)
                        for k in range(gamma):
                            if pl > k:
                                prop_at[k] += 1
                            if adl > k:
                                acc_at[k] += 1
            except ShapeContractError as exc:
                rejection = f"shape_contract: {exc}"
            # every rank must reach the collective even after a rejection
            flag = _reduce_sum(device, [1 if rejection else 0])[0]
            if flag:
                rejection = rejection or "shape_contract (other rank)"
                break
            n, pc, asum, psum = _reduce_sum(device, [n_local, prop_cnt, acc_sum, prop_sum])
            pa = _reduce_sum(device, prop_at)
            aa = _reduce_sum(device, acc_at)
            ps, vs = _reduce_float(device, [p_s, v_s])
            tot_propose += ps
            tot_verify += vs
            tau = asum / pc if pc else 0.0
            rows.append({
                "dataset": bench, "num_samples": n,
                "acceptance_length": tau,
                "draft_tokens_per_proposal": (psum / pc) if pc else 0.0,
                "verify_rate": (asum / (psum + pc)) if pc else 0.0,
                "accept_rates_by_position": [(aa[k] / pa[k]) if pa[k] else None for k in range(gamma)],
                "propose_s": ps, "verify_s": vs,
            })
            if rank == 0:
                print(f"[eval] {bench:14s} n={n:3d} tau={tau:.4f} propose/verify wall={ps:.0f}/{vs:.0f}s", flush=True)

        if rank == 0:
            taus = [float(r["acceptance_length"]) for r in rows]
            payload = {
                "harness": "climb/speculative_decoding",
                "package": args.package,
                "package_files_sha256": {str(f.relative_to(Path(args.source)/'draft_algo')): _file_sha(f)
                    for f in sorted((Path(args.source)/'draft_algo').rglob('*.py'))},
                "execution": "trusted_target_and_sampler_with_isolated_draft_hooks",
                "checkpoint_contract": args.checkpoint_contract,
                "ckpt": os.path.abspath(args.ckpt),
                "target": args.target,
                "prompts_dir": os.path.abspath(args.prompts_dir),
                "temperature": float(args.temperature),
                "seed": int(args.seed),
                "max_new_tokens": int(args.max_new_tokens),
                "gamma": gamma,
                "max_prompts_cap": args.max_prompts,
                "rejection": rejection,
                "tau_macro": (sum(taus) / len(taus)) if (taus and not rejection) else None,
                "rows": rows if not rejection else [],
                "timing": {"propose_s": tot_propose, "verify_s": tot_verify,
                           "propose_over_verify": (tot_propose / tot_verify) if tot_verify > 0 else None,
                           "eval_wall_s": round(time.time() - t_all, 1)},
                "active_param_budget": (proxy.budget if proxy is not None else {}),
            }
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            print(("REJECTED " + rejection) if rejection else f"tau_macro={payload['tau_macro']:.6f}", flush=True)
        if proxy is not None:
            proxy.close()
        dist.barrier()
    finally:
        try:
            if proxy is not None:
                proxy.close()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def _free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


if __name__ == "__main__":
    args = parse_args()
    # Raw bytes live outside the candidate source mount. Only this canonical
    # representation enters its jail; no candidate import participates in the
    # tensor census or in the embedding/head exemption decision.
    canonical = Path(args.source) / '_evaluation_checkpoint'
    try:
        args.checkpoint_contract = normalize_checkpoint(args.ckpt, canonical, args.target)
    except CheckpointError as exc:
        Path(args.out_json).write_text(json.dumps({'rejection': 'params', 'detail': str(exc)}))
        raise SystemExit(0)
    args.ckpt = str(canonical)
    os.environ.setdefault("MASTER_PORT", _free_port())
    torch.multiprocessing.spawn(run, args=(args, os.getpid()), nprocs=torch.cuda.device_count())
