"""Private entrypoint inside the whole-call native resource group."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline.configuration import load_configuration
from pipeline.step_2_runner import run_evaluation


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Expected one private evaluation request')
    request = json.loads(Path(sys.argv[1]).read_text())
    config = load_configuration(Path(request['configuration']), Path(request['calibration']),
                                task=Path(__file__).resolve().parent.parent)
    run_evaluation(Path(request['source']), calibration=config.calibration,
                   system_inputs=config.system_inputs, physical_inputs=config.physical_inputs,
                   settings=config.settings, limits=config.limits, resources=config.resources,
                   workspace=Path(request['workspace']), bundle_root=Path(request['bundle_root']))


if __name__ == '__main__':
    main()
