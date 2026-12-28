"""Run the unchanged Snitch trace parser with a shared instruction cache.

Each process parses harts serially through the author's main function. Only
the lifetime and capacity of its pure disassembly cache change. Original Make
recipes still combine performance files and select the broadcast ROI.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
from functools import lru_cache
import hashlib
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time


PARSER_SHA256 = "d63d19c9a8d25007df6fcf960558e3f4c66f7afddcb043f783e67fbd5e8240c7"


def author_parser(gwaihir: Path) -> Path:
    paths = list((gwaihir / ".bender/git/checkouts").glob(
        "snitch_cluster-*/util/trace/gen_trace.py"))
    if len(paths) != 1 or hashlib.sha256(paths[0].read_bytes()).hexdigest() != PARSER_SHA256:
        raise ValueError("Expected the pinned original Snitch trace parser")
    return paths[0]


def initialize_parser() -> None:
    from snitch.util.trace import gen_trace
    if hashlib.sha256(Path(gen_trace.__file__).read_bytes()).hexdigest() != PARSER_SHA256:
        raise ValueError("Imported Snitch trace parser differs from the pinned source")
    # The original cache's complete (instruction, compiler, flags) key remains
    # unchanged, as does its miss function. No parsed hart state is cached.
    gen_trace.disasm_inst = lru_cache(maxsize=65536)(gen_trace.disasm_inst.__wrapped__)


def parse_hart(task: tuple[str, str, str]) -> dict:
    from snitch.util.trace import gen_trace
    directory, hart, llvm_mc = task
    root = Path(directory)
    # Preserve warning behavior when a worker starts the next original hart.
    gen_trace.__dict__.pop("__warningregistry__", None)
    previous = sys.argv
    sys.argv = ["gen_trace.py", str(root / "logs" / f"trace_hart_{hart}.dasm"),
                "--mc-exec", llvm_mc, "--mc-flags", "-disassemble -mcpu=snitch",
                "--permissive", "--dma-trace", str(root / f"dma_trace_{hart}_00000.log"),
                "--dump-hart-perf", str(root / "logs" / f"hart_{hart}_perf.json"),
                "--dump-dma-perf", str(root / "logs" / f"dma_{hart}_perf.json"),
                "-o", str(root / "logs" / f"trace_hart_{hart}.txt")]
    started = time.monotonic()
    try:
        with (root / "trace_workers" / f"{hart}.log").open("w") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                result = gen_trace.main()
    finally:
        sys.argv = previous
    return {"hart": hart, "exit_code": result, "wall_time_s": time.monotonic() - started,
            "cache": gen_trace.disasm_inst.cache_info()._asdict()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gwaihir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--elf", type=Path, required=True)
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--llvm-mc", type=Path,
                        default=Path("/opt/task-noc-snitch-llvm/bin/llvm-mc"))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("The job budget must be positive")
    root, directory = args.gwaihir.resolve(), args.run_dir.resolve()
    snitch = author_parser(root).parents[2]
    (directory / "trace_workers").mkdir(exist_ok=False)
    harts = [f"{hart:05x}" for hart in range(1, 145)]
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize_parser,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        workers = list(pool.map(parse_hart, [
            (str(directory), hart, str(args.llvm_mc)) for hart in harts]))
    record = {"adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "author_parser_sha256": PARSER_SHA256, "jobs": args.jobs,
              "parse_wall_time_s": time.monotonic() - started, "workers": workers}
    (directory / "trace_execution.json").write_text(json.dumps(record, indent=2) + "\n")
    if any(worker["exit_code"] != 0 for worker in workers):
        raise RuntimeError("Original trace parser failed; see trace_workers logs")
    command = ["make", f"-j{args.jobs}", "-f", str(snitch / "make/common.mk"),
               "-f", str(root / "target/sim/traces.mk"),
               f"GW_ROOT={root}", f"SN_ROOT={snitch}",
               f"SN_CFG={root}/cfg/snitch_cluster.json",
               f"SN_LLVM_BINROOT={args.llvm_mc.parent}", "DEBUG=ON", f"SIM_DIR={directory}",
               f"SN_BINARY={args.elf.resolve()}",
               f"ROI_SPEC={root}/experiments/vc/roi/tree.json", str(directory / "logs/roi.json")]
    # Completed per-hart products satisfy the original dependencies. Make now
    # performs the original aggregate and ROI rules with their original inputs.
    # Include their original Makefiles directly: the unrelated top-level build
    # queries Bender, which tries to create locks in the read-only installation.
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
