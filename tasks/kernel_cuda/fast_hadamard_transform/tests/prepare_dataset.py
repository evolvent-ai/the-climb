#!/usr/bin/env python3
"""Generate deterministic FHT rotation traces and the weak reference image."""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path

DEFINITION = "fht_online_rotation_bf16"
OP = "fht"
SHAPES = (4096, 8192, 16384, 32768, 7168, 14336, 28672)
TOKEN_GROUPS = {
    "prefill": (4096, 8192, 16384),
    "decode": (1, 8, 32),
    "mixed": (256, 1024),
}
TOTAL = 88

def baseline_source(reference: str) -> str:
    return reference + "\n"

def packed_solution(name: str, author: str, description: str, source: str) -> dict:
    return {
        "name": name,
        "definition": DEFINITION,
        "author": author,
        "spec": {
            "language": "python",
            "target_hardware": ["NVIDIA B200"],
            "entry_point": "main.py::run",
            "dependencies": [],
            "destination_passing_style": False,
            "binding": "torch",
        },
        "description": description,
        "sources": [{"path": "main.py", "content": source}],
    }

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--source", type=Path, required=True); ap.add_argument("--visible", type=Path, required=True); args = ap.parse_args()
    source, visible = args.source.resolve(), args.visible.resolve()
    if source.exists(): shutil.rmtree(source)
    if visible.exists(): shutil.rmtree(visible)
    (source / "definitions" / OP).mkdir(parents=True); (source / "workloads" / OP).mkdir(parents=True)
    (source / "solutions" / "baseline" / "fht" / DEFINITION).mkdir(parents=True)
    definition = json.loads(Path("/app/definition.json").read_text())
    (source / "definitions" / OP / f"{DEFINITION}.json").write_text(json.dumps(definition, indent=2) + "\n")
    records=[]
    for i in range(TOTAL):
        d = SHAPES[i % len(SHAPES)]
        group_name = ("prefill", "decode", "mixed")[i % 3]
        token_choices = TOKEN_GROUPS[group_name]
        tokens = token_choices[(i // 3) % len(token_choices)]
        records.append({"definition": DEFINITION, "solution": None, "workload": {"uuid": f"fht-{i:04d}", "axes": {"num_tokens": tokens, "d": d}, "inputs": {"x": {"type": "random"}}}, "evaluation": None})
    (source / "workloads" / OP / f"{DEFINITION}.jsonl").write_text("".join(json.dumps(x, separators=(",", ":")) + "\n" for x in records))
    baseline = {"name":"fht_baseline","definition":DEFINITION,"author":"The Climb Bench","spec":{"language":"python","target_hardware":["NVIDIA B200"],"entry_point":"main.py::run","dependencies":[],"destination_passing_style":False,"binding":"torch"},"description":"Correctness-first FP32 iterative FHT reference.","sources":[{"path":"main.py","content":baseline_source(definition["reference"])}]}
    (source / "solutions" / "baseline" / "fht" / DEFINITION / "fht_baseline.json").write_text(json.dumps(baseline,indent=2)+"\n")
    anchors = Path("/opt/task_grader/anchors")
    anchor_specs = (
        ("task-fht-l1-dao", "dao_l1.py", "Dao-AILab; The Climb Bench QC wrapper", "Pinned Dao fast-hadamard-transform L1."),
        ("task-fht-l2-hadacore-sm100", "hadacore_l2.py", "Meta/IBM; The Climb Bench QC sm100 port", "HadaCore-B200 SM100a tensor-core FWHT on 2^k and factorized tensor-core 28N."),
    ) if anchors.is_dir() else ()
    for name, filename, author, description in anchor_specs:
        destination = source / "solutions" / "human" / "fht" / DEFINITION
        destination.mkdir(parents=True, exist_ok=True)
        payload = packed_solution(
            name,
            author,
            description,
            (anchors / filename).read_text(encoding="utf-8"),
        )
        (destination / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    # The dev set IS the benchmark: all 88 workloads, byte-identical to the
    # grader's list (owner ruling 2026-08-27 - no hidden split; values are
    # regenerated for every run, so holding the shapes is not holding the
    # scored tensors).
    (visible / "definitions" / OP).mkdir(parents=True); (visible / "workloads" / OP).mkdir(parents=True); (visible / "solutions" / "baseline" / "fht" / DEFINITION).mkdir(parents=True)
    shutil.copy2(source / "definitions" / OP / f"{DEFINITION}.json", visible / "definitions" / OP / f"{DEFINITION}.json")
    (visible / "workloads" / OP / f"{DEFINITION}.jsonl").write_text("".join(json.dumps(x,separators=(",", ":"))+"\n" for x in records))
    shutil.copy2(source / "solutions" / "baseline" / "fht" / DEFINITION / "fht_baseline.json", visible / "solutions" / "baseline" / "fht" / DEFINITION / "fht_baseline.json")
    print(f"generated {len(records)} FHT workloads; exposed all {len(records)} as the dev set")

if __name__ == "__main__": main()
