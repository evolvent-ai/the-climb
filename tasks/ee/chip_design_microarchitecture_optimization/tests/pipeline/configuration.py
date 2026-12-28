"""Load the immutable evaluator recipe installed by QC after calibration.

Hashes bind configuration and code bytes. Their authority comes from private,
root-owned installation, not from accepting a candidate-supplied signature.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .calibration import FrozenCalibration, content_digest, load_calibration
from .step_2_runner import EvaluationLimits, EvaluationResources, SCHEDULE
from .physical_stage import PhysicalInputs, PhysicalLimits, PhysicalSettings
from .system_stage import SystemInputs, SystemLimits
from resource_limits import ResourceLimits


def implementation_digest(task: Path) -> str:
    files = [*task.glob('environment/build/*.py'), *task.glob('environment/physical/*.py'),
             *task.glob('environment/physical/*.sv'), *task.glob('environment/simulation/*.sv'),
             *task.glob('environment/physical/*.tcl'), *task.glob('environment/simulation/*.py'),
             *task.glob('environment/simulation/*.svh'), *task.glob('environment/simulation/*.cpp'),
             *task.glob('environment/vendor/*.v'),
             *task.glob('tests/_handout/**/*.sv'),
             *task.glob('tests/pipeline/*.py')]
    files += [task / name for name in ('environment/source_lock.json',
                                      'environment/feedback.py', 'tests/loop_test_cli.py',
                                      'tests/verify.py', 'tests/evaluation_worker.py',
                                      'tests/retention_worker.py')]
    return content_digest({str(path.relative_to(task)): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in sorted(files)})


def absolute_path(value: object) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute() or '..' in Path(value).parts:
        raise ValueError('Evaluator inputs need fixed absolute paths')
    return Path(value)


@dataclass(frozen=True)
class EvaluatorConfiguration:
    sha256: str
    system_inputs: SystemInputs
    physical_inputs: PhysicalInputs
    settings: PhysicalSettings
    limits: EvaluationLimits
    resources: EvaluationResources
    aggregate: ResourceLimits
    calibration: FrozenCalibration


def load_configuration(path: Path, calibration_path: Path, *, task: Path) -> EvaluatorConfiguration:
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or set(raw) != {'contents', 'sha256'}:
        raise ValueError('Expected a private evaluator configuration envelope')
    data = raw['contents']
    if not isinstance(data, dict) or content_digest(data) != raw['sha256']:
        raise ValueError('Evaluator configuration digest mismatch')
    if set(data) != {'format', 'schedule', 'release_blocked', 'implementation_sha256', 'system_inputs',
                     'physical_inputs', 'settings', 'limits', 'resources', 'aggregate',
                     'clock_periods_ps'} or type(data['format']) is not int or data['format'] != 2:
        raise ValueError('Unexpected evaluator configuration schema')
    if data['schedule'] != SCHEDULE:
        raise ValueError('The evaluator requires the approved parallel execution schedule')
    if data['release_blocked'] is not False:
        raise ValueError('The evaluator configuration has not passed QC')
    if data['implementation_sha256'] != implementation_digest(task):
        raise ValueError('Installed evaluator code differs from the calibrated version')
    system = SystemInputs(**{name: absolute_path(value) for name, value in data['system_inputs'].items()})
    physical = PhysicalInputs(**{name: absolute_path(value) for name, value in data['physical_inputs'].items()})
    settings = dict(data['settings'])
    if settings.get('pdn_file') is not None:
        settings['pdn_file'] = absolute_path(settings['pdn_file'])
    settings = PhysicalSettings(**settings)
    limits = dict(data['limits'])
    limits['system'] = SystemLimits(**limits['system'])
    limits['physical'] = PhysicalLimits(**limits['physical'])
    limits = EvaluationLimits(**limits)
    if limits.cleanup_seconds < 30:
        raise ValueError('The installed evaluator must reserve process-group cleanup time')
    resources = EvaluationResources(**{name: ResourceLimits(**value)
                                       for name, value in data['resources'].items()})
    aggregate = ResourceLimits(**data['aggregate'])
    if (not aggregate.delegate_children or resources.system.delegate_children
            or resources.physical.delegate_children):
        raise ValueError('Only the aggregate budget may delegate stage groups')
    if (resources.system.cpu_equivalents + 5 * resources.physical.cpu_equivalents
            > aggregate.cpu_equivalents
            or resources.system.memory_mib + 5 * resources.physical.memory_mib
            >= aggregate.memory_mib):
        raise ValueError('The system, five physical allocations and controller memory must fit the aggregate')
    if system.gwaihir != physical.gwaihir or system.bender != physical.bender:
        raise ValueError('Both frontends must use the same locked dependency context')
    calibration = load_calibration(calibration_path, evaluation_sha256=raw['sha256'],
                                   payload_bits=settings.payload_bits)
    if data['clock_periods_ps'] != list(calibration.clock_periods_ps):
        raise ValueError('Configuration clocks differ from the signed baseline runs')
    return EvaluatorConfiguration(raw['sha256'], system, physical, settings, limits,
                                  resources, aggregate, calibration)
