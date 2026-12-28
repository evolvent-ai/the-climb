"""One capture/test/five-point path for the trusted evaluator controller.

The enclosing controller must reserve and enforce the frozen CPU/memory
allocation, measure its aggregate peak, and serialize loop-test calls. This
module owns stage order and a single deadline; it does not provision workers
or replace the shared candidate executor used by the concrete stages.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import sys
from threading import Event
import time

from .calibration import FrozenCalibration
from .feedback import PhysicalResult, TestResult, cycle_ratio_geomean, summarize
from .physical_stage import PhysicalInputs, PhysicalLimits, PhysicalSettings
from .system_stage import BUILD, SystemInputs, SystemLimits, controller_command
from .limited_stage import run_limited_stage
from .step_1_submission import capture
from resource_limits import ResourceLimits
from implementation_config import select_config
from network_context import validate_descriptor, verify_context
from rtl_snapshot import verify_snapshot
from .router_contract_execution import compare_contracts, validate_contract


SCHEDULE = 'capture_then_system_and_five_physical_parallel'


@dataclass(frozen=True)
class PilotPlan:
    """Unscored QC execution before a measured five-point baseline exists."""
    clock_periods_ps: tuple[float, ...]
    payload_bits: int
    evaluation_sha256: str
    manifest_sha256: None = None


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


@dataclass(frozen=True)
class EvaluationLimits:
    total_seconds: float
    cleanup_seconds: float
    system: SystemLimits
    physical: PhysicalLimits

    def __post_init__(self):
        for value in (self.total_seconds, self.cleanup_seconds):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Expected finite positive evaluation budgets")
        if not self.cleanup_seconds < self.total_seconds <= 7200:
            raise ValueError("Evaluation must reserve cleanup within the two-hour ceiling")


@dataclass(frozen=True)
class EvaluationResources:
    system: ResourceLimits
    physical: ResourceLimits

    def __post_init__(self):
        if any(not isinstance(value, ResourceLimits) for value in (self.system, self.physical)):
            raise ValueError('Both evaluation stages require explicit native resource limits')


def bind_physical_point(point: dict, system: dict) -> dict:
    """A completed physical point is eligible only for the tested specialization."""
    if PhysicalResult(**point['result']).costs is None:
        return point
    try:
        if point.get('network_context') != system['network_context']:
            raise ValueError('The physical point used a different generated network context')
        compare_contracts(system['router_contract'], point['router_contract'])
    except (ValueError, KeyError, TypeError) as error:
        return {**point, 'result': asdict(PhysicalResult(None)),
                'error': f'Router contract differs from the tested system: {type(error).__name__}: {error}'}
    return point


def run_evaluation(source: Path, *, calibration: FrozenCalibration | PilotPlan,
                   system_inputs: SystemInputs, physical_inputs: PhysicalInputs,
                   settings: PhysicalSettings, limits: EvaluationLimits,
                   workspace: Path, bundle_root: Path,
                   resources: EvaluationResources) -> dict:
    """Run one immutable submission, retaining full evidence privately.

    Official `calibration` comes from the QC-owned manifest. A QC PilotPlan
    records raw outcomes without providing reference costs or any score.
    System and physical jobs share one capture and run concurrently. Physical
    outcomes become eligible only after the original system tests pass.
    Per-point failures do not cancel other clocks or synthesize missing costs.
    """
    if settings.payload_bits != calibration.payload_bits:
        raise ValueError("The physical setting differs from the calibrated instance")
    clocks = calibration.clock_periods_ps
    if len(clocks) != 5 or any(a <= b for a, b in zip(clocks, clocks[1:])):
        raise ValueError("Exactly five ordered QC clock targets are required")
    started = time.monotonic()
    deadline = started + limits.total_seconds - limits.cleanup_seconds
    workspace.mkdir(parents=True, exist_ok=False)
    bundle_root.mkdir(parents=True, exist_ok=False)
    record = {"calibration_sha256": calibration.manifest_sha256,
              "evaluation_sha256": calibration.evaluation_sha256,
              "payload_bits": calibration.payload_bits,
              "test_result": asdict(TestResult(False, "build")),
              "system": None, "physical": [], "clock_periods_ps": list(clocks),
              "schedule": SCHEDULE,
              "network_context": None,
              "native_stage_resources": asdict(resources)}
    write_json(workspace / 'receipt.json', record)
    cancel = Event()
    network_context = workspace / 'network_context'

    def physical(index: int, rtl: Path, rtl_sha256: str) -> dict:
        clock = clocks[index]
        remaining = deadline - time.monotonic()
        if remaining <= 0 or cancel.is_set():
            return {"clock_ps": clock, "rtl_sha256": rtl_sha256,
                    "result": asdict(PhysicalResult(None, timed_out=True)),
                    "error": "The evaluation ended before this point started"}
        point_limits = replace(limits.physical,
                               total_seconds=min(limits.physical.total_seconds, remaining),
                               flow_seconds=min(limits.physical.flow_seconds, remaining),
                               certification_seconds=min(limits.physical.certification_seconds, remaining))
        try:
            workspace_point = workspace / f"physical_{index}"
            point = run_limited_stage('physical', {
                'rtl': rtl, 'expected_rtl_sha256': rtl_sha256, 'inputs': asdict(physical_inputs),
                'network_context': network_context, 'expected_network_context': expected_context,
                'verilator_root': system_inputs.verilator.parent.parent,
                'workspace': workspace_point, 'bundle': bundle_root / f"physical_{index}",
                'clock_ps': clock, 'settings': asdict(settings), 'limits': asdict(point_limits),
            }, workspace_point, limits=resources.physical,
                timeout=remaining + limits.cleanup_seconds / 2, cancel_event=cancel)
            if (PhysicalResult(**point['result']).costs is not None
                    and point.get('network_context') != expected_context):
                raise ValueError('Physical controller used a different generated network context')
            return point
        except Exception as error:
            return {"clock_ps": clock, "rtl_sha256": rtl_sha256,
                    "result": asdict(PhysicalResult(None)),
                    "error": f"Physical controller failed: {type(error).__name__}: {error}"}

    def system(rtl: Path, rtl_sha256: str) -> dict:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or cancel.is_set():
            return {'result': asdict(TestResult(False, 'timeout'))}
        system_limits = replace(limits.system,
                                total_seconds=min(limits.system.total_seconds, remaining))
        try:
            tested = run_limited_stage('system', {
                'source': rtl, 'inputs': asdict(system_inputs), 'workspace': workspace / 'system',
                'network_context': network_context, 'expected_network_context': expected_context,
                'bundle': bundle_root / 'system', 'payload_bits': calibration.payload_bits,
                'limits': asdict(system_limits),
            }, workspace / 'system', limits=resources.system,
                timeout=system_limits.total_seconds + limits.cleanup_seconds / 2, cancel_event=cancel)
            test = TestResult(**tested['result'])
            if test.ok and tested['capture']['rtl_sha256'] != rtl_sha256:
                raise ValueError('The tested source differs from the common captured RTL')
            if test.ok and tested.get('network_context') != expected_context:
                raise ValueError('The tested system used a different generated network context')
            if test.ok and validate_contract(tested['router_contract'], 'system')['network_context'] != expected_context:
                raise ValueError('The tested system lacks its verified router contract')
            return tested
        except Exception as error:
            return {'result': asdict(TestResult(False, 'build')),
                    'error': f'System controller failed: {type(error).__name__}: {error}'}

    try:
        rtl = workspace / 'rtl'
        try:
            record['capture'] = capture(source, system_inputs.baseline, rtl)
        except Exception as error:
            record['error'] = f'Submission capture failed: {type(error).__name__}: {error}'
            return record
        rtl_sha256 = record['capture']['rtl_sha256']
        record["rtl_sha256"] = rtl_sha256
        write_json(workspace / 'receipt.json', record)
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('The evaluation ended before network-context preparation')
            command = [sys.executable, str(BUILD / 'network_context.py'),
                       '--gwaihir', str(system_inputs.gwaihir), '--bender', str(system_inputs.bender),
                       '--output', str(network_context), '--method', 'candidate',
                       '--rtl-snapshot', str(rtl), '--payload-bits', str(calibration.payload_bits)]
            prepared = controller_command(command, workspace / 'network_preparation.log', timeout=remaining)
            record['network_preparation'] = prepared
            if prepared['timed_out'] or prepared.get('cancelled'):
                raise TimeoutError('Common network-context preparation timed out')
            if prepared['exit_code'] != 0:
                raise ValueError('Common network-context preparation failed')
            expected_context = verify_context(network_context)
            if (verify_snapshot(rtl)['rtl_sha256'] != rtl_sha256
                    or expected_context['rtl_sha256'] != rtl_sha256
                    or expected_context['payload_bits'] != calibration.payload_bits
                    or expected_context['implementation_config'] != asdict(select_config(
                        'candidate', rtl / 'hw/synth/floo_synth_params_pkg.sv'))):
                raise ValueError('The common network context differs from the captured RTL or QC width')
            record['network_context'] = expected_context
            write_json(workspace / 'receipt.json', record)
        except Exception as error:
            record['test_result'] = asdict(TestResult(False, 'timeout' if isinstance(error, TimeoutError)
                                                    else 'build'))
            record['error'] = f'Network-context preparation failed: {type(error).__name__}: {error}'
            return record
        results = [None] * 5
        with ThreadPoolExecutor(max_workers=6) as pool:
            try:
                futures = {pool.submit(system, rtl, rtl_sha256): None}
                futures.update({pool.submit(physical, i, rtl, rtl_sha256): i for i in range(5)})
                for future in as_completed(futures):
                    index = futures[future]
                    if index is None:
                        tested = future.result()
                        record.update(system=tested, test_result=tested['result'])
                        if not tested['result']['ok']:
                            cancel.set()
                        else:
                            results = [bind_physical_point(point, tested) if point is not None else None
                                       for point in results]
                            write_json(workspace / 'physical_progress.json', results)
                        write_json(workspace / 'receipt.json', record)
                    else:
                        point = future.result()
                        results[index] = (bind_physical_point(point, record['system'])
                                          if record['test_result']['ok'] else point)
                        # Private progress may precede the system outcome. The
                        # enclosing controller discards it unless tests pass.
                        write_json(workspace / 'physical_progress.json', results)
            finally:
                # On exceptions this executes before the pool waits for its
                # running workers, so their supervisors can reap descendants.
                cancel.set()
        if record['test_result']['ok']:
            try:
                if (verify_context(network_context) != expected_context
                        or verify_snapshot(rtl)['rtl_sha256'] != rtl_sha256):
                    raise ValueError('Common source identity changed during parallel evaluation')
            except (OSError, ValueError, KeyError, TypeError) as error:
                record['test_result'] = asdict(TestResult(False, 'build'))
                record['error'] = f'Common source verification failed: {type(error).__name__}: {error}'
        if record['test_result']['ok']:
            record['physical'] = results
        else:
            record['discarded_physical'] = results
        return record
    finally:
        record["wall_time_s"] = time.monotonic() - started
        write_json(workspace / "receipt.json", record)


def evaluation_feedback(record: dict, calibration: FrozenCalibration, *,
                        wall_time_s: float, peak_memory_gib: float) -> dict:
    """Produce Q5 only after the enclosing controller measures and reaps jobs."""
    if (record["calibration_sha256"] != calibration.manifest_sha256
            or record["evaluation_sha256"] != calibration.evaluation_sha256
            or record["payload_bits"] != calibration.payload_bits
            or record["clock_periods_ps"] != list(calibration.clock_periods_ps)
            or record['schedule'] != SCHEDULE):
        raise ValueError("Evaluation receipt belongs to a different QC calibration")
    test = TestResult(**record["test_result"])
    points = record["physical"]
    if len(points) != (5 if test.ok else 0):
        raise ValueError("Evaluation did not finish the required system and physical checks")
    if any(point["clock_ps"] != calibration.clock_periods_ps[i]
           or point["rtl_sha256"] != record["rtl_sha256"]
           for i, point in enumerate(points)):
        raise ValueError("Physical clocks or source identity differ from the tested snapshot")
    ratio = None
    if test.ok:
        context = validate_descriptor(record.get('network_context'))
        if (context['rtl_sha256'] != record['rtl_sha256']
                or context.get('payload_bits') != record['payload_bits']
                or record['system']['capture']['rtl_sha256'] != record['rtl_sha256']
                or record['system'].get('network_context') != context
                or any(PhysicalResult(**point['result']).costs is not None
                       and point.get('network_context') != context for point in points)):
            raise ValueError('Generated network context differs from the tested system or physical points')
        system_contract = record['system']['router_contract']
        if validate_contract(system_contract, 'system')['network_context'] != context:
            raise ValueError('The tested system lacks its verified router contract')
        for point in points:
            if PhysicalResult(**point['result']).costs is not None:
                compare_contracts(system_contract, point['router_contract'])
        ratio = cycle_ratio_geomean(record['system'].get('cycles'), calibration.baseline_cycles)
    return summarize(test, tuple(PhysicalResult(**point["result"]) for point in points),
                     calibration.normalization, wall_time_s=wall_time_s,
                     peak_memory_gib=peak_memory_gib, cycle_ratio=ratio)
