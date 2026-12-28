"""mlp — executable training entry.

    python interface.py --out-dir runs/<name> --compile-full [climb.train passthrough flags]

Use --compile-full for the same whole-model compilation mode as final retraining.

Convenience wrapper over the FROZEN trainer module: it launches

    torchrun --standalone --nproc_per_node=<visible GPUs> -m climb.train ...

Every recipe knob (optimizer, WSD schedule, token budget, fixed data order,
seed) is enforced inside the frozen files climb/train.py + climb/config.py
(task.toml [files].fixed, hash-checked at score time) — editing THIS wrapper
changes nothing the grader honours: loop-test scores your submitted checkpoint
directly, and the final verifier retrains your MLP design by invoking the
frozen module itself from restored pristine sources. The one editable scoring
surface is climb/mlp.py.
"""
from __future__ import annotations

import os
import argparse
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--nproc", type=int)
    args, flags = parser.parse_known_args()
    try:
        import torch
        nproc = max(1, torch.cuda.device_count())
    except Exception:  # noqa: BLE001 — CPU fallback for smoke use
        nproc = 1
    nproc = args.nproc or nproc
    cmd = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
        "-m", "climb.train", *flags,
    ]
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", os.path.dirname(os.path.abspath(__file__)))
    env.setdefault("OMP_NUM_THREADS", "4")
    print("[interface] " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
