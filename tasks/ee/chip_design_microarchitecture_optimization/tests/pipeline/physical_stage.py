"""Rebuild and independently audit one fixed-clock physical implementation.

The controller supplies the frozen setting and captured RTL identity. Every
invocation prepares fresh inputs and runs the complete flow; checkpoints from
local development are never accepted as submissions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time

from .feedback import PhysicalResult
from .physical import audit_point
from .system_stage import BUILD, controller_command

from .certify_link import certify
from .physical_execution import finish, prepare_bundle
from rtl_snapshot import verify_snapshot
from network_context import verify_context
from .router_contract_execution import build as elaborate_router


@dataclass(frozen=True)
class PhysicalInputs:
    gwaihir: Path
    bender: Path


@dataclass(frozen=True)
class PhysicalSettings:
    payload_bits: int
    router_width_um: float
    router_height_um: float
    hold_margin_ps: float
    klayout_scope: str
    pdn_file: Path | None = None
    max_routing_layer: str = "M7"
    pin_layout: str = "legacy"

    def __post_init__(self):
        if (type(self.payload_bits) is not int or self.payload_bits not in (128, 256, 512)
                or self.klayout_scope not in {"original", "lef-route-geometry"}
                or self.max_routing_layer not in {"M7", "M9"}
                or self.pin_layout not in {"legacy", "directional"}):
            raise ValueError("Invalid fixed physical setting")
        for value, lower, upper in ((self.router_width_um, 100, 500),
                                    (self.router_height_um, 100, 500),
                                    (self.hold_margin_ps, 0, 200)):
            if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError("Invalid fixed physical geometry or repair margin")


@dataclass(frozen=True)
class PhysicalLimits:
    total_seconds: float
    flow_seconds: float
    certification_seconds: float

    def __post_init__(self):
        if any(type(value) not in (int, float) or not 0 < value <= 7200 for value in
               (self.total_seconds, self.flow_seconds, self.certification_seconds)):
            raise ValueError("Invalid physical evaluation budgets")


def run_physical_point(rtl: Path, expected_rtl_sha256: str, inputs: PhysicalInputs,
                       workspace: Path, bundle: Path, *, clock_ps: float,
                       settings: PhysicalSettings, limits: PhysicalLimits,
                       network_context: Path, expected_network_context: dict,
                       verilator_root: Path) -> dict:
    if (type(clock_ps) not in (int, float) or not math.isfinite(clock_ps)
            or not 100 <= clock_ps <= 10000):
        raise ValueError("Invalid fixed clock target")
    if (not isinstance(expected_rtl_sha256, str) or len(expected_rtl_sha256) != 64
            or any(c not in "0123456789abcdef" for c in expected_rtl_sha256)):
        raise ValueError("Expected the captured RTL SHA256")
    started = time.monotonic()
    deadline = started + limits.total_seconds
    workspace.mkdir(parents=True, exist_ok=False)
    record = {"result": asdict(PhysicalResult(None)), "stages": {}, "failures": [],
              "release_calibrated": False, "clock_ps": clock_ps,
              "rtl_sha256": expected_rtl_sha256, "payload_bits": settings.payload_bits}

    def remaining() -> float:
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("The physical evaluation deadline expired")
        return value

    def same_snapshot() -> None:
        if verify_snapshot(rtl)["rtl_sha256"] != expected_rtl_sha256:
            raise ValueError("Physical implementation did not use the tested RTL snapshot")
        if verify_context(network_context) != expected_network_context:
            raise ValueError('The common network context changed during physical implementation')
        if (expected_rtl_sha256 != expected_network_context['rtl_sha256']
                or settings.payload_bits != expected_network_context['payload_bits']):
            raise ValueError('The physical source or width differs from the common network context')

    try:
        same_snapshot()
        preparation = workspace / "prepared"
        command = [sys.executable, str(BUILD / "prepare_physical.py"),
                   "--gwaihir", str(inputs.gwaihir), "--bender", str(inputs.bender),
                   "--output", str(preparation), "--method", "candidate",
                   "--rtl-snapshot", str(rtl), "--clock-ps", str(clock_ps),
                   "--network-context", str(network_context),
                   "--payload-bits", str(settings.payload_bits),
                   "--router-width-um", str(settings.router_width_um),
                   "--router-height-um", str(settings.router_height_um),
                   "--hold-margin-ps", str(settings.hold_margin_ps),
                   "--klayout-scope", settings.klayout_scope,
                   "--max-routing-layer", settings.max_routing_layer,
                   "--pin-layout", settings.pin_layout]
        if settings.pdn_file is not None:
            command += ["--pdn-file", str(settings.pdn_file)]
        prepared = controller_command(command, workspace / "preparation.log", timeout=remaining())
        record["stages"]["preparation"] = prepared
        if prepared["timed_out"] or prepared.get("cancelled"):
            raise TimeoutError("Physical source preparation timed out")
        if prepared["exit_code"] != 0:
            record["failures"].append("Physical source preparation failed")
            return record
        captured = prepare_bundle(preparation, bundle)
        if captured["rtl_snapshot"]["rtl_sha256"] != expected_rtl_sha256:
            raise ValueError("Physical source bundle differs from the tested RTL")
        if captured['network_context'] != expected_network_context:
            raise ValueError('The prepared physical point differs from the common network context')
        record['network_context'] = captured['network_context']
        elaborated = elaborate_router('physical', bundle, workspace / 'router_contract',
                                      timeout=min(limits.flow_seconds, remaining()),
                                      verilator_root=verilator_root)
        record['router_contract'] = elaborated
        if elaborated['supervision']['timed_out'] or elaborated['supervision'].get('cancelled'):
            raise TimeoutError('Physical router-contract elaboration timed out')
        if not elaborated['ok']:
            record['failures'].append('Physical router-contract elaboration failed')
            return record
        same_snapshot()
        ran = finish(bundle, workspace / "flow", timeout=min(limits.flow_seconds, remaining()))
        record["stages"]["flow"] = ran
        if ran["timed_out"] or ran.get("cancelled"):
            raise TimeoutError("The complete physical flow timed out")
        if not ran["flow_completed"]:
            record["failures"].append("The complete physical flow failed")
            return record
        directory = workspace / "flow/output"
        recounted = certify(directory, workspace / "link_certificate",
                            timeout=min(limits.certification_seconds, remaining()))
        record["stages"]["link_certificate"] = recounted
        if recounted["timed_out"] or recounted.get("cancelled"):
            raise TimeoutError("Independent link accounting timed out")
        audit = audit_point(directory, flow_exit_code=ran["flow_exit_code"],
                            certified_link_bits=recounted["certified_link_bits"])
        record.update(result=asdict(PhysicalResult(audit.costs)),
                      failures=list(audit.failures), measurements=audit.measurements)
        same_snapshot()
        return record
    except TimeoutError as error:
        record.update(result=asdict(PhysicalResult(None, timed_out=True)), error=str(error))
        return record
    except (OSError, ValueError, KeyError, TypeError) as error:
        record.update(result=asdict(PhysicalResult(None)), error=f"{type(error).__name__}: {error}")
        return record
    finally:
        record["wall_time_s"] = time.monotonic() - started
        (workspace / "receipt.json").write_text(json.dumps(record, indent=2) + "\n")
