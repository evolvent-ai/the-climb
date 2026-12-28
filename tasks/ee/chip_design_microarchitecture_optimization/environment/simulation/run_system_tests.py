"""Run the original Gwaihir VC programs, verification, and cycle extraction.

This is the public development path, also used by the evaluator with frozen
inputs and explicit limits. Standalone defaults differ from the task profile.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time

import shared_execution
import run_author_traces


SIZES = (1024, 2048, 4096, 8192, 16384, 32768)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def trace_inventory(directory: Path) -> dict:
    """Check that logging covers the original 16 clusters and 9 harts each."""
    harts = {int(p.stem.rsplit("_", 1)[1], 16)
             for p in (directory / "logs").glob("trace_hart_*.dasm")}
    dmas = {int(p.stem.split("_")[2], 16)
            for p in directory.glob("dma_trace_*_00000.log")}
    expected_harts = set(range(1, 145))
    expected_dmas = set(range(9, 145, 9))
    return {
        "complete": harts == expected_harts and dmas == expected_dmas,
        "snitch_hart_count": len(harts), "dma_channel_count": len(dmas),
        "missing_snitch_harts": sorted(expected_harts - harts),
        "unexpected_snitch_harts": sorted(harts - expected_harts),
        "missing_dma_harts": sorted(expected_dmas - dmas),
        "unexpected_dma_harts": sorted(dmas - expected_dmas),
    }


def run_stage(command: list[str], name: str, directory: Path, *, cwd: Path,
              env: dict[str, str], timeout: float,
              cancel_event: threading.Event) -> dict:
    """Keep full diagnostics and bound the entire process group."""
    started = time.monotonic()
    usage = directory / f"{name}.usage.json"
    record = {"command": command, "timeout": False, "cancelled": False, "exit_code": None}
    timed = ["/usr/bin/time", "-o", str(usage), "-f",
             '{"wall_time_s":%e,"peak_memory_kib":%M}', *command]
    with (directory / f"{name}.log").open("w") as log:
        if cancel_event.is_set():
            return {**record, "cancelled": True, "wall_time_s": time.monotonic() - started}
        process = subprocess.Popen(timed, cwd=cwd, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                if cancel_event.is_set():
                    record["cancelled"] = True
                    break
                remaining = started + timeout - time.monotonic()
                if remaining <= 0:
                    record["timeout"] = True
                    break
                try:
                    process.wait(timeout=min(.1, remaining))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            record["exit_code"] = process.wait()
    record["wall_time_s"] = time.monotonic() - started
    record["memory_method"] = "GNU time maximum child RSS; not aggregate process-tree memory"
    # GNU time may prefix its JSON with an unsuccessful-exit diagnostic.
    if usage.exists():
        for line in usage.read_text().splitlines():
            if line.startswith("{"):
                record["usage"] = json.loads(line)
    return record


def run_size(args: argparse.Namespace, size: int, env: dict[str, str],
             postprocess_lock: threading.Lock, cancel_event: threading.Event) -> dict:
    root = args.gwaihir
    directory = args.output / str(size)
    # A fresh directory prevents an old success marker or memory dump from
    # satisfying this run. Failed runs are retained for local diagnosis.
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "logs").mkdir()
    elf = args.software / str(size) / "multicast_benchmark.elf"
    host = root / "sw/cheshire/tests/simple_offload.spm.elf"
    result = {"size_bytes": size, "elf_sha256": sha256(elf),
              "host_elf_sha256": sha256(host), "stages": {},
              "testbench_ok": False, "cycles_available": False, "trace_inventory_ok": False}
    if cancel_event.is_set():
        return {**result, "cancelled": True}
    simulated_host = host if args.shared_inputs is None else args.shared_inputs / "cheshire.elf"
    simulated_elf = elf if args.shared_inputs is None else args.shared_inputs / f"multicast_{size}.elf"
    command = ["stdbuf", "-oL", "-eL", str(args.simulator), "+BOOTMODE=0", "+PRELMODE=3",
               f"+CHS_BINARY={simulated_host}", f"+SN_BINARY={simulated_elf}"]
    if args.execution_mode == "shared":
        simulation = shared_execution.run_simulation(
            command, directory, simulator=args.simulator, env=env, timeout=args.sim_timeout,
            cancel_event=cancel_event,
        )
    else:
        simulation = run_stage(command, "simulation", directory, cwd=directory,
                               env=env, timeout=args.sim_timeout, cancel_event=cancel_event)
    result["stages"]["simulation"] = simulation
    transcript = (directory / "simulation.log").read_text(errors="replace")
    result["eoc_success"] = bool(re.search(r"\] SUCCESS(?:\s|$)", transcript))
    if (simulation["exit_code"] != 0 or simulation["timeout"]
            or simulation.get("cancelled") or not result["eoc_success"]):
        return result
    python = str(args.python_runtime / "bin/python")
    verify = run_stage(
        [python, str(root / "experiments/vc/verify.py"), "unused-with-no-ipc", str(elf),
         "--no-ipc", "--memdump", str(directory / "l2mem.bin"), "--memaddr", "0x70000000"],
        "verification", directory, cwd=directory, env=env, timeout=args.postprocess_timeout,
        cancel_event=cancel_event,
    )
    result["stages"]["verification"] = verify
    result["testbench_ok"] = (verify["exit_code"] == 0
                               and not verify["timeout"] and not verify["cancelled"])
    if not result["testbench_ok"]:
        return result
    result["trace_inventory"] = trace_inventory(directory)
    result["trace_inventory_ok"] = result["trace_inventory"]["complete"]
    if not result["trace_inventory_ok"]:
        return result
    # One case's original parser/Make postprocessing uses the whole budget.
    # Simulation stays parallel; the lock bounds postprocessing concurrency.
    wait_started = time.monotonic()
    with postprocess_lock:
        if cancel_event.is_set():
            return {**result, "cancelled": True}
        result["postprocess_wait_s"] = time.monotonic() - wait_started
        traces = run_stage(
            [python, str(Path(__file__).with_name("run_author_traces.py")),
             "--gwaihir", str(root), "--run-dir", str(directory),
             "--elf", str(elf), "--jobs", str(args.jobs)],
            "traces", directory, cwd=root, env=env, timeout=args.postprocess_timeout,
            cancel_event=cancel_event,
        )
    result["stages"]["traces"] = traces
    if traces["exit_code"] != 0 or traces["timeout"] or traces["cancelled"]:
        return result
    cycles = run_stage(
        [python, str(Path(__file__).with_name("report_cycles.py")),
         "--gwaihir", str(root), "--run-dir", str(directory)],
        "cycles", directory, cwd=root, env=env, timeout=args.postprocess_timeout,
        cancel_event=cancel_event,
    )
    result["stages"]["cycles"] = cycles
    if cycles["exit_code"] == 0 and not cycles["timeout"] and not cycles["cancelled"]:
        result["cycles"] = json.loads((directory / "cycles.json").read_text())
        result["cycles_available"] = True
    return result


def run_cases(args: argparse.Namespace, env: dict[str, str], report: dict) -> None:
    """Cancel other cases on failure, then join their supervised processes."""
    postprocess_lock = threading.Lock()
    cancel = threading.Event()
    with ThreadPoolExecutor(max_workers=report["parallel_sims"]) as pool:
        try:
            pending = {pool.submit(run_size, args, size, env, postprocess_lock, cancel): size
                       for size in args.sizes}
            for future in as_completed(pending):
                try:
                    result = future.result()
                except Exception as error:
                    result = {"size_bytes": pending[future], "stages": {},
                              "testbench_ok": False, "cycles_available": False,
                              "trace_inventory_ok": False,
                              "error": f"{type(error).__name__}: {error}"}
                if not all(result.get(field) is True for field in
                           ("testbench_ok", "cycles_available", "trace_inventory_ok")):
                    cancel.set()
                report["runs"].append(result)
                report["runs"].sort(key=lambda run: run["size_bytes"])
                (args.output / "system_results.json").write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps(result), flush=True)
        finally:
            # EOF/exception also stops active simulations before pool shutdown.
            cancel.set()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gwaihir", type=Path, default=Path("/work/src/gwaihir"))
    parser.add_argument("--software", type=Path, default=Path("/work/software"))
    parser.add_argument("--simulator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python-runtime", type=Path,
                        help="QC runtime location; defaults to the locked Gwaihir venv")
    parser.add_argument("--sizes", type=int, choices=SIZES, nargs="+", default=list(SIZES))
    parser.add_argument("--sim-timeout", type=float, default=1800)
    parser.add_argument("--postprocess-timeout", type=float, default=600)
    parser.add_argument("--jobs", type=int, default=24,
                        help="Trace/Make job budget; one case's postprocessing runs at a time")
    parser.add_argument("--parallel-sims", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--execution-mode", choices=("native", "shared"), default="native",
                        help="Shared uses the repository executor for compiled RTL; requires outer root")
    args = parser.parse_args()
    if len(set(args.sizes)) != len(args.sizes) or args.jobs < 1:
        parser.error("Sizes must be distinct and the job budget positive")
    workers = min(args.parallel_sims, len(args.sizes), args.jobs)
    for field in ("gwaihir", "software", "simulator", "output"):
        setattr(args, field, getattr(args, field).resolve())
    args.python_runtime = (args.python_runtime or args.gwaihir / ".venv").absolute()
    if not (args.python_runtime / "bin/python").is_file():
        parser.error("The selected Python runtime is not installed")
    args.output.mkdir(parents=True, exist_ok=False)
    args.shared_inputs = None
    execution_identity = None
    if args.execution_mode == "shared":
        args.shared_inputs, execution_identity = shared_execution.prepare_inputs(
            args.gwaihir / "sw/cheshire/tests/simple_offload.spm.elf",
            {size: args.software / str(size) / "multicast_benchmark.elf" for size in args.sizes},
        )
    env = dict(os.environ, BENDER_GIT_SUBMODULES="false", BENDER_LOCAL="true",
               SN_LLVM_BINROOT="/opt/task-noc-snitch-llvm/bin")
    env["PATH"] = f"{args.python_runtime}/bin:/work/tools:{env['PATH']}"
    started = time.monotonic()
    report = {"sizes": args.sizes, "simulator_sha256": sha256(args.simulator),
              "execution_mode": args.execution_mode, "execution_identity": execution_identity,
              "parallel_sims": workers, "postprocess_jobs_per_case": args.jobs,
              "postprocess_scheduling": "serial cases; original parser with per-worker disassembly cache, then original Make",
              "python_runtime": str(args.python_runtime),
              "runner_sha256": sha256(Path(__file__)),
              "author_verify_sha256": sha256(args.gwaihir / "experiments/vc/verify.py"),
              "author_roi_sha256": sha256(args.gwaihir / "experiments/vc/roi/tree.json"),
              "author_cycles_sha256": sha256(args.gwaihir / "experiments/vc/experiments.py"),
              "trace_adapter_sha256": sha256(Path(run_author_traces.__file__)),
              "author_trace_sha256": sha256(run_author_traces.author_parser(args.gwaihir)),
              "release_validated": False, "runs": []}
    # Each original program runs a separate simulator in a fresh directory.
    # Only immutable RTL/ELFs/tools are shared; all traces and memory dumps are
    # case-local. A failed case cannot invalidate another case's files.
    run_cases(args, env, report)
    report.update(
        wall_time_s=time.monotonic() - started,
        testbench_ok=len(report["runs"]) == len(args.sizes)
            and all(r["testbench_ok"] for r in report["runs"]),
        cycles_available=len(report["runs"]) == len(args.sizes)
            and all(r["cycles_available"] for r in report["runs"]),
        trace_inventory_ok=len(report["runs"]) == len(args.sizes)
            and all(r["trace_inventory_ok"] for r in report["runs"]),
        full_six_sizes=sorted(args.sizes) == list(SIZES),
    )
    (args.output / "system_results.json").write_text(json.dumps(report, indent=2) + "\n")
    # Missing ROI is an incomplete migration, never a new performance threshold.
    raise SystemExit(0 if report["testbench_ok"] and report["cycles_available"] else 1)


if __name__ == "__main__":
    main()
