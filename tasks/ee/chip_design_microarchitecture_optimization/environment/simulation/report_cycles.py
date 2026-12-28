"""Call the author's unchanged VC ROI cycle calculations."""

import argparse
import importlib.util
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gwaihir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    from snitch.util.experiments.SimResults import SimResults

    source = args.gwaihir / "experiments/vc/experiments.py"
    spec = importlib.util.spec_from_file_location("author_vc_experiments", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = SimResults(args.run_dir, source="roi")
    cycles = {name: int(getattr(module, name)(results))
              for name in ("total_cycles", "m2c_cycles", "c2c_cycles")}
    (args.run_dir / "cycles.json").write_text(json.dumps(cycles, indent=2) + "\n")
    print(json.dumps(cycles))


if __name__ == "__main__":
    main()
