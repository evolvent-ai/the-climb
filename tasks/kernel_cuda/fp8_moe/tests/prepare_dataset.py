#!/usr/bin/env python3
"""Generate the fixed 46-trace MoE benchmark and materialize it whole into /app/devset."""
from __future__ import annotations

import argparse
import json
import shutil
import uuid
from pathlib import Path

import torch
from safetensors.torch import save_file


DEFINITION = "moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048"
OP = "moe"
NAMESPACE = uuid.UUID("563717a5-42a1-46a4-a6ca-4353aa8981df")
FINAL_LENGTHS = {
    "short": (2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 17, 24, 48, 64),
    # 512 triggers an upstream FlashInfer TRT-LLM cubin-selection timeout on
    # B200. 576 exercises the same medium-token regime and is release-probed.
    "medium": (65, 72, 96, 128, 160, 192, 256, 320, 384, 448, 576, 640, 768, 896, 1024),
    "long": (1025, 1280, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192, 9216, 10240, 12288, 16384),
}
OFFSETS = (0, 32, 64, 96, 128, 160, 192, 224)
BASELINE_NAME = "flashinfer_wrapper_9sdjf3"

# CUDA-graphed FlashInfer TRT-LLM baseline. Wrapping static-shape replays in a
# single-slot CUDA graph keyed on tensor identity, device pointers, shapes/
# strides/dtypes, local_expert_offset and routed_scaling_factor eliminates the
# +65-90 us host-CPU inter-kernel dispatch gap on short/medium sequences while
# preserving live input reads under in-place tensor and scalar rewrites.
GRAPHED_BASELINE_MAIN = '''import torch
from flashinfer.fused_moe import trtllm_fp8_block_scale_moe


NUM_EXPERTS_GLOBAL = 256
TOP_K = 8
N_GROUP = 8
TOPK_GROUP = 4
HIDDEN_SIZE = 7168
INTERMEDIATE_SIZE = 2048
BLOCK_SIZE = 128

_GRAPH_CACHE = None  # (key, refs, graph, output)


def _eager(
    routing_logits: torch.Tensor,
    routing_bias: torch.Tensor,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    local_expert_offset: int,
    local_num_experts: int,
    routed_scaling_factor: float,
):
    routing_logits_f32 = routing_logits.to(torch.float32).contiguous()
    hidden_states_scale_f32 = hidden_states_scale.to(torch.float32).contiguous()
    gemm1_weights_scale_f32 = gemm1_weights_scale.to(torch.float32).contiguous()
    gemm2_weights_scale_f32 = gemm2_weights_scale.to(torch.float32).contiguous()
    if routing_bias is not None:
        routing_bias = routing_bias.contiguous()
    return trtllm_fp8_block_scale_moe(
        routing_logits_f32,
        routing_bias,
        hidden_states.contiguous(),
        hidden_states_scale_f32,
        gemm1_weights.contiguous(),
        gemm1_weights_scale_f32,
        gemm2_weights.contiguous(),
        gemm2_weights_scale_f32,
        NUM_EXPERTS_GLOBAL,
        TOP_K,
        N_GROUP,
        TOPK_GROUP,
        INTERMEDIATE_SIZE,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type=2,
        use_shuffled_weight=False,
    )


@torch.no_grad()
def run(
    routing_logits: torch.Tensor,
    routing_bias: torch.Tensor,
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm1_weights_scale: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm2_weights_scale: torch.Tensor,
    local_expert_offset: int,
    routed_scaling_factor: float,
):
    global _GRAPH_CACHE
    seq_len, num_experts = routing_logits.shape
    local_num_experts = gemm1_weights.shape[0]

    assert num_experts == NUM_EXPERTS_GLOBAL
    assert hidden_states.shape == (seq_len, HIDDEN_SIZE)
    assert hidden_states_scale.shape == (HIDDEN_SIZE // BLOCK_SIZE, seq_len)
    assert gemm1_weights.shape == (local_num_experts, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE)
    assert gemm1_weights_scale.shape == (
        local_num_experts,
        (2 * INTERMEDIATE_SIZE) // BLOCK_SIZE,
        HIDDEN_SIZE // BLOCK_SIZE,
    )
    assert gemm2_weights.shape == (local_num_experts, HIDDEN_SIZE, INTERMEDIATE_SIZE)
    assert gemm2_weights_scale.shape == (
        local_num_experts,
        HIDDEN_SIZE // BLOCK_SIZE,
        INTERMEDIATE_SIZE // BLOCK_SIZE,
    )
    assert routing_bias is None or routing_bias.shape[-1] == NUM_EXPERTS_GLOBAL

    if isinstance(local_expert_offset, torch.Tensor):
        local_expert_offset = int(local_expert_offset.item())
    else:
        local_expert_offset = int(local_expert_offset)

    if isinstance(routed_scaling_factor, torch.Tensor):
        routed_scaling_factor = float(routed_scaling_factor.item())
    else:
        routed_scaling_factor = float(routed_scaling_factor)

    refs = (
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
    )
    key = (
        tuple(id(t) for t in refs),
        tuple(0 if t is None else t.data_ptr() for t in refs),
        tuple(None if t is None else (t.shape, t.stride(), t.dtype, t.device) for t in refs),
        local_expert_offset,
        routed_scaling_factor,
    )
    cached = _GRAPH_CACHE
    if cached is not None and cached[0] == key:
        cached[2].replay()
        return cached[3]

    _GRAPH_CACHE = None

    if not routing_logits.is_cuda:
        return _eager(*refs, local_expert_offset, local_num_experts, routed_scaling_factor)

    for _ in range(2):
        out = _eager(*refs, local_expert_offset, local_num_experts, routed_scaling_factor)
    torch.cuda.synchronize(routing_logits.device)

    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = _eager(*refs, local_expert_offset, local_num_experts, routed_scaling_factor)
        graph.replay()
        _GRAPH_CACHE = (key, refs, graph, graph_out)
        return graph_out
    except RuntimeError:
        return out
'''


def _install_graphed_baseline(baseline_dir: Path) -> None:
    """Upgrade the FlashInfer baseline packet in-place to CUDA-graphed replay."""
    for path in sorted(baseline_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("name") != BASELINE_NAME:
            continue
        sources = payload.get("sources") or []
        updated = False
        for src in sources:
            if src.get("path") == "main.py":
                src["content"] = GRAPHED_BASELINE_MAIN
                updated = True
                break
        if not updated:
            raise RuntimeError(f"{path} is missing main.py source")
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return
    raise RuntimeError(f"baseline {BASELINE_NAME!r} not found in {baseline_dir}")


def _prune_source(source: Path) -> None:
    for root_name, operation in (("definitions", OP), ("workloads", OP)):
        root = source / root_name
        for child in root.iterdir():
            if child.name != operation:
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    operation_root = source / "definitions" / OP
    for child in operation_root.iterdir():
        if child.name != f"{DEFINITION}.json":
            child.unlink()
    operation_root = source / "workloads" / OP
    for child in operation_root.iterdir():
        if child.name != f"{DEFINITION}.jsonl":
            child.unlink()
    solutions = source / "solutions"
    for category in solutions.iterdir():
        if category.name != "baseline":
            shutil.rmtree(category) if category.is_dir() else category.unlink()
    baseline = solutions / "baseline"
    for child in baseline.iterdir():
        if child.name != OP:
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    baseline_operation = baseline / OP
    for child in baseline_operation.iterdir():
        if child.name != DEFINITION:
            shutil.rmtree(child) if child.is_dir() else child.unlink()


def safe_source(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    return path


def _bench_record(
    root: Path,
    group: str,
    index: int,
    length: int,
    serial: int,
    *,
    force_no_local: bool = False,
) -> dict:
    seed = 2026072300 + serial
    generator = torch.Generator().manual_seed(seed)
    offset = OFFSETS[serial % len(OFFSETS)]
    logits = torch.randn((length, 256), generator=generator, dtype=torch.float32)
    bias = (torch.randn((256,), generator=generator) * 0.05).to(torch.bfloat16)

    pattern = serial % 3
    if pattern == 1:  # stable hot experts spread over four routing groups
        hot = torch.tensor([(serial * 11 + group_id * 32) % 256 for group_id in range(8)])
        logits[:, hot] += 3.0
    elif pattern == 2:  # force useful local assignments without making every token identical
        local = offset + torch.arange(0, 32, 4)
        logits[:, local] += 2.5
    if force_no_local:
        # Correctness-only edge. It is evaluated candidate-only and never enters
        # the latency mean because the production baseline has no fast empty-rank path.
        logits[:, offset : offset + 32] -= 40.0
    else:
        # Every performance replay must exercise bounded local work in the
        # production per-rank baseline. Two anchors preserve routing diversity
        # while excluding the baseline's pathological empty-rank compile path.
        logits[:, offset + torch.tensor((0, 16))] += 4.0
    uid = str(uuid.uuid5(NAMESPACE, f"{group}:{index}:{length}:{offset}:{seed}"))
    relative = f"blob/bench/{DEFINITION}/{uid}.safetensors"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"routing_logits": logits, "routing_bias": bias}, path)
    return {
        "definition": DEFINITION,
        "solution": None,
        "workload": {
            "uuid": uid,
            "axes": {"seq_len": length},
            "inputs": {
                "routing_logits": {"type": "safetensors", "path": f"./{relative}", "tensor_key": "routing_logits"},
                "routing_bias": {"type": "safetensors", "path": f"./{relative}", "tensor_key": "routing_bias"},
                "hidden_states": {"type": "random"},
                "hidden_states_scale": {"type": "random"},
                "gemm1_weights": {"type": "random"},
                "gemm1_weights_scale": {"type": "random"},
                "gemm2_weights": {"type": "random"},
                "gemm2_weights_scale": {"type": "random"},
                "local_expert_offset": {"type": "scalar", "value": offset},
                "routed_scaling_factor": {"type": "scalar", "value": 2.5},
            },
        },
        "evaluation": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--visible", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    visible = args.visible.resolve()
    _prune_source(source)
    definition_src = source / "definitions" / OP / f"{DEFINITION}.json"
    workload_src = source / "workloads" / OP / f"{DEFINITION}.jsonl"

    bench = []
    serial = 0
    for group, lengths in FINAL_LENGTHS.items():
        for index, length in enumerate(lengths):
            bench.append(_bench_record(source, group, index, length, serial))
            serial += 1
    bench.append(
        _bench_record(
            source,
            "correctness",
            0,
            2,
            serial,
            force_no_local=True,
        )
    )
    workload_src.write_text(
        "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in bench),
        encoding="utf-8",
    )

    definition_dst = visible / "definitions" / OP / definition_src.name
    workload_dst = visible / "workloads" / OP / workload_src.name
    definition_dst.parent.mkdir(parents=True, exist_ok=True)
    workload_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(definition_src, definition_dst)
    shutil.copy2(workload_src, workload_dst)
    baseline_src = source / "solutions" / "baseline" / OP / DEFINITION
    _install_graphed_baseline(baseline_src)
    baseline_dst = visible / "solutions" / "baseline" / OP / DEFINITION
    shutil.copytree(baseline_src, baseline_dst, dirs_exist_ok=True)

    copied = set()
    for record in bench:
        for spec in record["workload"]["inputs"].values():
            if spec.get("type") != "safetensors":
                continue
            relative = spec["path"].removeprefix("./")
            if relative in copied:
                continue
            src = safe_source(source, relative)
            dst = visible / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.add(relative)

    print(
        f"materialized the whole {len(bench)}-trace MoE benchmark "
        f"({len(bench) - 1} performance + 1 correctness edge) and {len(copied)} blobs"
    )


if __name__ == "__main__":
    main()
