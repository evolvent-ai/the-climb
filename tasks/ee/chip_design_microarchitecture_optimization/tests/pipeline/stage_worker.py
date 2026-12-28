"""Private request entrypoint for an independently limited trusted stage."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.physical_stage import PhysicalInputs, PhysicalLimits, PhysicalSettings, run_physical_point
from pipeline.system_stage import SystemInputs, SystemLimits, run_system_stage


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Expected one private stage request')
    request = json.loads(Path(sys.argv[1]).read_text())
    arguments = request['arguments']
    arguments['workspace'] = Path(arguments['workspace'])
    arguments['bundle'] = Path(arguments['bundle'])
    arguments['network_context'] = Path(arguments['network_context'])
    if request['kind'] == 'system':
        arguments['source'] = Path(arguments['source'])
        arguments['inputs'] = SystemInputs(**{key: Path(value)
                                              for key, value in arguments['inputs'].items()})
        arguments['limits'] = SystemLimits(**arguments['limits'])
        run_system_stage(**arguments)
    elif request['kind'] == 'physical':
        arguments['rtl'] = Path(arguments['rtl'])
        arguments['verilator_root'] = Path(arguments['verilator_root'])
        arguments['inputs'] = PhysicalInputs(**{key: Path(value)
                                                for key, value in arguments['inputs'].items()})
        settings = arguments['settings']
        if settings['pdn_file'] is not None:
            settings['pdn_file'] = Path(settings['pdn_file'])
        arguments['settings'] = PhysicalSettings(**settings)
        arguments['limits'] = PhysicalLimits(**arguments['limits'])
        run_physical_point(**arguments)
    else:
        raise ValueError('Unknown trusted stage')


if __name__ == '__main__':
    main()
