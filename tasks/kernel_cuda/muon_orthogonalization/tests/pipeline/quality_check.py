"""Run the Muon quality gates over a trace-set directory: every staged solution on every case, verdicts saved as JSON."""
import json
import sys
from pathlib import Path

from flashinfer_bench import TraceSet
from flashinfer_bench.compile import BuilderRegistry

sys.path.insert(0, str(Path(__file__).resolve().parent))
import muon_quality  # noqa: E402

DEVICE = "cuda:0"


def main() -> None:
    root, out = Path(sys.argv[1]), sys.argv[2]
    trace_set = TraceSet.from_path(str(root))
    [definition] = trace_set.definitions.values()
    workloads = trace_set.workloads[definition.name]
    registry = BuilderRegistry.get_instance()
    verdicts = {}
    for solution in trace_set.solutions[definition.name]:
        try:
            runnable = registry.build(definition, solution)
        except Exception as exc:
            reason = f"build failed: {str(exc)[-2000:]}"
            verdicts[solution.name] = {trace.workload.uuid: muon_quality.blank_verdict(reason) for trace in workloads}
            continue
        verdicts[solution.name] = {
            trace.workload.uuid: muon_quality.check_case(definition, runnable, trace.workload.axes, DEVICE)
            for trace in workloads
        }
        registry.cleanup()
    Path(out).write_text(json.dumps(verdicts, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
