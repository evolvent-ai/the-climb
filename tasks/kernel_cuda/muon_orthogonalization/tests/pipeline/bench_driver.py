"""Run the flashinfer-bench benchmark over a trace-set directory and save the traces.

Each workload's ``M`` input names the operand file the runner synthesized for
this run, so the benchmark times the matrix the quality check judged.
"""
import json
import logging
import sys
from pathlib import Path

import torch
from flashinfer_bench import Benchmark, BenchmarkConfig, TraceSet
from flashinfer_bench.data import save_jsonl_file


def main() -> None:
    root, out, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(message)s")
    torch.manual_seed(seed)
    config = BenchmarkConfig(**json.loads((root / "protocol.json").read_text(encoding="utf-8")))
    benchmark = Benchmark(TraceSet.from_path(str(root)), config)
    try:
        result = benchmark.run_all(dump_traces=False)
    finally:
        benchmark.close()
    save_jsonl_file([trace for traces in result.traces.values() for trace in traces], out)


if __name__ == "__main__":
    main()
