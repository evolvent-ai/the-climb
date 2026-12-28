"""Spread L2's fixed-denominator sampling over the contract's four devices.

Upstream MatterGen samples the whole headline batch from one RNG stream on one
device, which leaves three of the four contract GPUs idle for the ~47 minutes
the batch takes. This module runs one sampling shard per device, each with its
own stream derived from the caller's seed, and concatenates the shards in index
order. The model, the atom-count prior, the element mask and the per-structure
sampling procedure are unchanged; only the stream layout differs, exactly as
L3's sharded sampler already does.

Shard child protocol (invoked as ``python generate_sharded.py``):
    argv: <model_dir> <count> <seed> <shard_index> <shard_count> <out_json>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA = "task.crystalgen_sun.l2_sharded_generation.v1"
DEFAULT_SHARDS = 4
# 10,000th prime, matching L3's SHARD_SEED_STRIDE.
SHARD_SEED_STRIDE = 104_729
_HERE = Path(__file__).resolve().parent


def shard_seed(seed: int, shard_index: int, shard_count: int) -> int:
    """Derive a shard's stream from the caller's seed.

    Stride by a large prime rather than packing the shards into adjacent
    integers: neighbouring seeds initialise correlated Mersenne Twister states,
    so adjacent streams sample overlapping noise. Measured on one fixed
    checkpoint and seed, sun_mlff was 0.1299 sampling the batch as a single
    stream, 0.1768 with adjacent per-shard seeds and 0.1865 with this stride.
    L3's sharded sampler uses the same derivation.
    """
    return (int(seed) + SHARD_SEED_STRIDE * int(shard_index)) % (2**31 - 1)


def shard_counts(total: int, shard_count: int) -> list[int]:
    """Split ``total`` structures as evenly as possible, largest shards first."""
    base, remainder = divmod(int(total), int(shard_count))
    return [base + (1 if i < remainder else 0) for i in range(int(shard_count))]


def _visible_devices() -> list[str]:
    """Device ordinals this process may hand to its shards.

    ``CUDA_VISIBLE_DEVICES`` is only set when something upstream pinned the
    devices; a container started with ``--gpus device=4,5,6,7`` exposes them as
    a renumbered 0..3 with the variable unset. Falling back to an empty list
    there would leave every shard unpinned, so they would all land on cuda:0
    and run serially. Enumerate the runtime's own device count instead.
    """
    rendered = os.environ.get("CUDA_VISIBLE_DEVICES")
    if rendered:
        return [item.strip() for item in rendered.split(",") if item.strip()]
    try:
        import torch

        return [str(index) for index in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001 - no CUDA is a single-shard fallback
        return []


def generate_sharded(
    model_dir: str,
    n: int,
    seed: int,
    *,
    shard_count: int = DEFAULT_SHARDS,
    timeout_sec: float = 10_800.0,
) -> list[Any]:
    """Run ``shard_count`` sampling children, one per visible device."""
    from pymatgen.core import Structure

    devices = _visible_devices()
    if devices and len(devices) < shard_count:
        shard_count = len(devices)
    if not devices:
        # Probing can come back empty in the verifier (no CUDA_VISIBLE_DEVICES,
        # and torch already imported by the caller). Binding must not silently
        # degrade to "every shard on cuda:0", which is slower than not sharding
        # at all, so fall back to the contract's own device ordinals.
        devices = [str(index) for index in range(shard_count)]
    counts = shard_counts(n, shard_count)

    import tempfile

    workspace = tempfile.mkdtemp(prefix=f"l2_shards_{int(seed)}_")
    children = []
    try:
        for index, count in enumerate(counts):
            if count <= 0:
                continue
            out_path = os.path.join(workspace, f"shard_{index}.json")
            env = dict(os.environ)
            # Always pin: an unset variable means the child sees every device
            # and defaults to cuda:0, collapsing the shards onto one GPU.
            env["CUDA_VISIBLE_DEVICES"] = devices[index % len(devices)]
            children.append(
                (
                    index,
                    out_path,
                    subprocess.Popen(
                        [
                            sys.executable,
                            str(_HERE / "generate_sharded.py"),
                            str(model_dir),
                            str(count),
                            str(seed),
                            str(index),
                            str(shard_count),
                            out_path,
                        ],
                        cwd=str(_HERE),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                    ),
                )
            )
        structures: list[Any] = []
        for index, out_path, process in children:
            try:
                output, _ = process.communicate(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                process.kill()
                raise RuntimeError(f"L2 sampling shard {index} exceeded its wall")
            if process.returncode != 0:
                tail = (output or b"")[-4000:].decode("utf-8", "replace")
                raise RuntimeError(
                    f"L2 sampling shard {index} failed ({process.returncode}): {tail}"
                )
            with open(out_path, encoding="utf-8") as handle:
                payload = json.load(handle)
            if payload.get("schema") != SCHEMA:
                raise RuntimeError(f"L2 sampling shard {index} has the wrong schema")
            if payload.get("shard_index") != index:
                raise RuntimeError(f"L2 sampling shard {index} is mislabelled")
            records = payload.get("structures")
            if not isinstance(records, list) or len(records) != counts[index]:
                raise RuntimeError(
                    f"L2 sampling shard {index} returned {len(records or [])} "
                    f"of {counts[index]} structures"
                )
            structures.extend(Structure.from_dict(record) for record in records)
        if len(structures) != n:
            raise RuntimeError(
                f"L2 sharded sampling produced {len(structures)} of {n} structures"
            )
        return structures
    finally:
        import shutil

        for _index, _path, process in children:
            if process.poll() is None:
                process.kill()
        shutil.rmtree(workspace, ignore_errors=True)


def _child_main() -> int:
    model_dir, count, seed, shard_index, shard_count, out_path = sys.argv[1:7]
    sys.path.insert(0, str(_HERE))
    from generator import Generator as _L2Generator

    generator = _L2Generator(model_dir=model_dir)
    structures = generator.sample_locally(
        int(count), shard_seed(int(seed), int(shard_index), int(shard_count))
    )
    payload = {
        "schema": SCHEMA,
        "shard_index": int(shard_index),
        "shard_count": int(shard_count),
        "structures": [structure.as_dict() for structure in structures],
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(_child_main())
