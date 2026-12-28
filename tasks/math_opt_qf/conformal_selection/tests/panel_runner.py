"""Sixteen disjoint single-CPU workers evaluate one candidate's full panel."""

from __future__ import annotations

import multiprocessing
import os
import signal
import time
from multiprocessing.connection import wait

import hidden_generator
from evaluation_contract import bind_worker_to_parent
from pipeline.step_2_runner import run_suite

WORKERS = 16


def _worker(connection, app_dir, root, ordinal, cpu, deadline, python, parent_pid):
    bind_worker_to_parent(parent_pid)
    try:
        os.sched_setaffinity(0, [cpu])
        os.environ["TASK_CPU_AFFINITY_LOCK"] = "1"
        records = hidden_generator.final_suite(root, shard=ordinal, shards=WORKERS)
        result = run_suite(app_dir, records, max(0.1, deadline - time.monotonic()), python)
        result["worker"] = ordinal
        result["cpu"] = cpu
        connection.send(result)
    except BaseException as exc:
        connection.send({"status": "error", "worker": ordinal, "error_type": type(exc).__name__})
    finally:
        connection.close()


def run_panel(app_dir: str, root: int, timeout: float, python: str) -> dict:
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != WORKERS:
        raise RuntimeError("candidate arm must have exactly sixteen assigned CPUs")
    context = multiprocessing.get_context("fork")
    deadline = time.monotonic() + timeout
    processes, connections, results = [], [], []
    try:
        for ordinal, cpu in enumerate(cpus):
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(target=_worker, args=(sender, app_dir, root, ordinal, cpu, deadline, python, os.getpid()))
            process.start()
            sender.close()
            connections.append(receiver)
            processes.append(process)
        pending = list(connections)
        while pending:
            available = wait(pending, timeout=max(0.0, deadline - time.monotonic()))
            if not available:
                raise TimeoutError("complete candidate panel timed out")
            for connection in available:
                result = connection.recv()
                if result.get("status") != "ok":
                    raise RuntimeError(f"dataset worker failed: {result.get('error', result.get('error_type'))}; {result.get('stderr_tail', '')}")
                results.append(result)
                pending.remove(connection)
        for process in processes:
            process.join(timeout=max(0.0, deadline - time.monotonic()))
            if process.exitcode != 0:
                raise RuntimeError("dataset worker did not exit successfully")
        pairs = [(record, output) for result in results for record, output
                 in zip(result["records"], result["outputs"], strict=True)]
        pairs.sort(key=lambda pair: pair[0]["ordinal"])
        if [record["ordinal"] for record, _ in pairs] != list(range(hidden_generator.EXPECTED_EXECUTIONS)):
            raise RuntimeError("complete panel execution sequence mismatch")
        return {"status": "ok", "records": [record for record, _ in pairs],
                "outputs": [output for _, output in pairs],
                "workers": [{"worker": result["worker"], "cpu": result["cpu"],
                             "wall_sec": result["elapsed_s"], "cases": len(result["records"])} for result in results],
                "elapsed_s": timeout - max(0.0, deadline - time.monotonic())}
    finally:
        for process in processes:
            if process.is_alive():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.join(timeout=10)
        for connection in connections:
            connection.close()
