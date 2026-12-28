"""Trusted execution of the pinned ORFS physical evaluator in private job directories.

Only typed parameter values cross this boundary. Tool paths, scripts, constraints, libraries,
checks, and deadlines are supplied by the grader. Normalization is performed separately from
real measured baseline evidence; this module contains no reference PPA numbers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .domain import FIXED_CLOCK_PERIOD_NS, Domain, DomainError, canonicalize, configuration_key, load_domain
from .metrics import MetricError, finite_number

ORFS_COMMIT = "ce8d36a7fef0ab9c47d183bcf078bce0f60f5a54"
FLOW_VARIANT = "tuned"
VALID_PROFILES = ("feedback", "final")
FIXED_CLK_IO_PCT = 0.2
MAX_REPORT_BYTES = 64 * 1024 * 1024
MAX_METRICS_BYTES = 2 * 1024 * 1024
_SAFE_PATH = re.compile(r"/[A-Za-z0-9_./-]+\Z")
_RTL_PARAM_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_RTL_PARAM_VALUE = re.compile(r"[A-Za-z0-9_']+\Z")
_ROUTE_PREFIX = "detailedroute__route__"
_ROUTE_ITERATION = re.compile(r"detailedroute__route__drc_errors__iter:([1-9][0-9]*)\Z")
_ROUTE_SUMMARY = ("drc_errors", "wirelength", "vias", "vias__singlecut", "vias__multicut")
_ROUTE_REPEATED_DIAGNOSTICS = frozenset({
    "detailedroute__antenna_diodes_count",
    "detailedroute__antenna__violating__nets",
    "detailedroute__antenna__violating__pins",
})
_FLOW_INPUTS = (
    "Makefile",
    "designs/sky130hd/ibex/config.mk",
    "designs/sky130hd/ibex/constraint.sdc",
    "designs/src/ibex/ibex_core.v",
    "scripts/defaults.py",
    "scripts/defaults.yaml",
    "scripts/load.tcl",
    "platforms/sky130hd/config.mk",
    "platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib",
    "platforms/sky130hd/lef/sky130_fd_sc_hd.tlef",
    "platforms/sky130hd/lef/sky130_fd_sc_hd_merged.lef",
    "platforms/sky130hd/rcx_patterns.rules",
    "platforms/sky130hd/sky130hd.lyt",
    "platforms/sky130hd/drc/sky130hd.lydrc",
)


@dataclass(frozen=True)
class EvaluatorConfig:
    orfs_root: Path = Path("/opt/flow/OpenROAD-flow-scripts")
    openroad: Path = Path("/opt/flow/tools/OpenROAD/bin/openroad")
    yosys: Path = Path("/opt/flow/tools/yosys/bin/yosys")
    klayout: Path = Path("/usr/bin/klayout")
    make: Path = Path("/usr/bin/make")
    manifest: Path = Path("/opt/flow/toolchain_manifest.json")
    sdc_file: Path = Path("/opt/flow/fixed/ibex_sky130hd.sdc")
    threads: int = 8
    eda_seed: int = 0
    profile: str = "feedback"
    clock_period_ns: float = FIXED_CLOCK_PERIOD_NS
    clk_io_pct: float = FIXED_CLK_IO_PCT
    rtl_parameters: Mapping[str, str] | None = None
    domain: Domain | None = None


class EvaluationFailure(RuntimeError):
    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


def config_from_mapping(raw: Mapping[str, object], *, domain: Domain | None = None) -> EvaluatorConfig:
    """Read fixed evaluator.json settings; this mapping must never come from candidate code."""
    path_fields = {"orfs_root", "openroad", "yosys", "klayout", "make", "manifest", "sdc_file"}
    int_fields = {"threads", "eda_seed"}
    float_fields = {"clock_period_ns", "clk_io_pct"}
    if set(raw) - path_fields - int_fields - float_fields - {"profile", "rtl_parameters"}:
        raise EvaluationFailure("evaluator_error", "unknown evaluator configuration fields")
    settings: dict[str, object] = {"domain": domain}
    for name, value in raw.items():
        if name in path_fields:
            if not isinstance(value, str) or not value.startswith("/"):
                raise EvaluationFailure("evaluator_error", f"{name} must be an absolute path")
            settings[name] = Path(value)
        elif name in int_fields:
            if type(value) is not int:
                raise EvaluationFailure("evaluator_error", f"{name} must be an integer")
            settings[name] = value
        elif name == "profile":
            if type(value) is not str:
                raise EvaluationFailure("evaluator_error", f"{name} must be a string")
            settings[name] = value
        elif name == "rtl_parameters":
            if value is None:
                settings[name] = None
            else:
                if not isinstance(value, Mapping):
                    raise EvaluationFailure("evaluator_error", "rtl_parameters must be a mapping")
                parsed: dict[str, str] = {}
                for param_name, param_value in value.items():
                    if (type(param_name) is not str
                            or not _RTL_PARAM_NAME.fullmatch(param_name)
                            or type(param_value) is not str
                            or not _RTL_PARAM_VALUE.fullmatch(param_value)):
                        raise EvaluationFailure("evaluator_error", f"unsupported RTL parameter: {param_name!r}")
                    parsed[param_name] = param_value
                settings[name] = parsed
        else:
            if type(value) not in {int, float} or not math.isfinite(float(value)) or float(value) <= 0:
                raise EvaluationFailure("evaluator_error", f"{name} must be a finite positive number")
            elif name == "clk_io_pct" and float(value) >= 1:
                raise EvaluationFailure("evaluator_error", "clk_io_pct must be between 0 and 1")
            else:
                settings[name] = float(value)
    config = EvaluatorConfig(**settings)
    if config.profile not in VALID_PROFILES:
        raise EvaluationFailure("evaluator_error", f"unsupported profile: {config.profile!r}")
    return config


_SUPERVISOR = r'''
import json, os, select, signal, subprocess, sys, time
request = json.loads(sys.stdin.buffer.readline())
stopping = False
def stop(signum, frame):
    global stopping
    stopping = True
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
process = subprocess.Popen(request["argv"], cwd=request["cwd"], env=request["env"],
                           stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
reason = "cancelled"
try:
    while process.poll() is None:
        if stopping:
            break
        if time.monotonic() >= request["deadline"]:
            reason = "timeout"
            break
        readable, _, _ = select.select([sys.stdin.buffer], [], [], 0.1)
        if readable and not os.read(sys.stdin.fileno(), 1):
            break
    else:
        reason = "exited"
finally:
    # The EDA group is separate from this supervisor so all descendants can be killed.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
with open(request["result_path"], "x") as result:
    json.dump({"reason": reason, "returncode": process.returncode}, result)
'''

_AUDIT_TCL = r'''
utl::set_metrics_stage "audit__{}"
source $::env(SCRIPTS_DIR)/load.tcl
load_design 6_final.odb 6_final.sdc
set block [ord::get_db_block]
if {[$block getName] ne "ibex_core"} { error "unexpected final top" }
set clocks [all_clocks]
if {[llength $clocks] != 1} { error "expected exactly one fixed clock" }
set clk [lindex $clocks 0]
if {[get_name $clk] ne "core_clock"} { error "unexpected clock identity" }
set time_units "[sta::unit_scale_abbreviation time][sta::unit_suffix time]"
if {$time_units ne "ns"} { error "unexpected fixed timing units" }
# OpenSTA Clock::period is float32 seconds. Match the same native representation
# as create_clock, rather than a sub-ULP tolerance after conversion back to ns.
set native_period [$clk period]
set expected_clock_ns [expr {[info exists ::env(TASK_CLOCK_PERIOD_NS)] ? $::env(TASK_CLOCK_PERIOD_NS) : 15.0}]
binary scan [binary format f [sta::time_ui_sta $expected_clock_ns]] f expected_native_period
if {$native_period != $expected_native_period} { error "fixed clock period changed" }
set period [sta::time_sta_ui $native_period]
utl::metric_int "fixed_clock_verified" 1
set_propagated_clock [all_clocks]
read_spef $::env(RESULTS_DIR)/6_final.spef
set_power_activity -input -activity 0.1 -duty 0.5
utl::metric "time_units" $time_units
utl::metric_float "clock_period" $period
utl::metric "clock_period_observed_ns_exact" [format %.17g $period]
utl::metric "clock_period_native_s_exact" [format %.17g $native_period]
report_worst_slack_metric
report_worst_slack_metric -hold
report_power_metric
report_design_area_metrics
# Pinned Metrics.tcl emits timing__drv__hold_violation_count directly from
# sta::endpoint_violation_count min. It is not a rounded report-text statistic.
report_erc_metrics
set missing 0
set disconnected 0
set signal_nets 0
foreach net [$block getNets] {
    if {[$net getSigType] in {POWER GROUND}} { continue }
    set terminals [expr {[llength [$net getITerms]] + [llength [$net getBTerms]]}]
    if {$terminals <= 1} { continue }
    incr signal_nets
    if {[$net getWire] eq "NULL"} { incr missing }
    if {[$net isDisconnected]} { incr disconnected }
}
utl::metric_int "signal_nets" $signal_nets
utl::metric_int "missing_signal_wires" $missing
utl::metric_int "disconnected_signal_nets" $disconnected
utl::metric_int "antenna_violations" [check_antennas -report_file $::env(REPORTS_DIR)/antenna.rpt]
'''


def _read_regular(path: Path, limit: int, *, allow_empty: bool = False) -> bytes:
    """Capture an expected candidate artifact; missing or unreadable artifacts fail that point."""
    descriptor = None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit or (before.st_size == 0 and not allow_empty):
            raise EvaluationFailure("measurement_failed", f"invalid report file: {path.name}")
        chunks = []
        remaining = limit + 1
        while remaining:
            chunk = os.read(descriptor, min(remaining, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        after = os.fstat(descriptor)
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or remaining == 0:
            raise EvaluationFailure("measurement_failed", f"report changed during capture: {path.name}")
        return b"".join(chunks)
    except OSError as exc:
        raise EvaluationFailure(
            "measurement_failed", f"cannot read expected artifact {path.name}: {type(exc).__name__}"
        ) from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _json_object(path: Path) -> dict[str, object]:
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise EvaluationFailure("measurement_failed", f"duplicate metrics key: {key}")
            result[key] = value
        return result
    def reject(value: str) -> None:
        raise EvaluationFailure("measurement_failed", f"non-finite metrics token: {value}")
    try:
        result = json.loads(_read_regular(path, MAX_METRICS_BYTES), object_pairs_hook=unique, parse_constant=reject)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise EvaluationFailure("measurement_failed", f"invalid JSON report: {path.name}") from exc
    if not isinstance(result, dict):
        raise EvaluationFailure("measurement_failed", "metric report must be an object")
    return result


def parse_klayout_drc(path: Path) -> int:
    """Count violation records in an actual KLayout report database, not an exit-code placeholder."""
    payload = _read_regular(path, MAX_REPORT_BYTES)
    if b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper():
        raise EvaluationFailure("measurement_failed", "DRC report contains an XML declaration with entities")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise EvaluationFailure("measurement_failed", "invalid KLayout report database") from exc
    items = root.find("items")
    if root.tag != "report-database" or items is None or root.find("categories") is None:
        raise EvaluationFailure("measurement_failed", "unsupported KLayout report schema")
    if any(item.tag != "item" for item in items):
        raise EvaluationFailure("measurement_failed", "unexpected DRC report record")
    return len(items)


def parse_objectives(
    raw: Mapping[str, object], prefix: str, *, time_unit: str = "ns",
    clock_period_ns: float = FIXED_CLOCK_PERIOD_NS,
) -> dict[str, float]:
    """Read the pinned OpenROAD metric definitions: slack in declared time units, power in W, area in μm²."""
    scales = {"ns": 1.0, "ps": 0.001, "s": 1e9}
    if time_unit not in scales:
        raise MetricError("unsupported timing unit")
    period = finite_number(clock_period_ns, "clock period", positive=True)
    slack = finite_number(raw.get(f"{prefix}__timing__setup__ws"), "worst setup slack") * scales[time_unit]
    return {
        "delay_ns": finite_number(period - slack, "effective clock period", positive=True),
        "power_mw": finite_number(1000.0 * finite_number(raw.get(f"{prefix}__power__total"), "power", positive=True), "power_mw", positive=True),
        "area_um2": finite_number(raw.get(f"{prefix}__design__instance__area__stdcell"), "standard-cell area", positive=True),
    }


def _count(raw: Mapping[str, object], key: str) -> int:
    value = finite_number(raw.get(key), key)
    if value < 0 or not value.is_integer():
        raise EvaluationFailure("measurement_failed", f"invalid violation count: {key}")
    return int(value)


def _native_pairs(path: Path) -> list[tuple[str, object]]:
    """Preserve native metric emission order; nested objects and arrays are not this format."""
    class Pairs(list):
        pass
    def reject(value: str) -> None:
        raise EvaluationFailure("measurement_failed", f"non-finite native metric token: {value}")
    try:
        pairs = json.loads(_read_regular(path, MAX_METRICS_BYTES), object_pairs_hook=Pairs, parse_constant=reject)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise EvaluationFailure("measurement_failed", f"invalid native JSON report: {path.name}") from exc
    if not isinstance(pairs, Pairs) or any(isinstance(value, (list, dict)) for _, value in pairs):
        raise EvaluationFailure("measurement_failed", "native metrics must be a flat object")
    return pairs


def parse_native_stage_metrics(path: Path, stage: str) -> dict[str, object]:
    """Drop only four documented non-scoring diagnostics emitted by repeated placement."""
    if stage not in {"cts", "globalroute"}:
        raise EvaluationFailure("evaluator_error", "unsupported native stage metric policy")
    ignored = {f"{stage}__design__instance__displacement__{part}" for part in ("total", "mean", "max")}
    ignored.add(f"{stage}__route__wirelength__estimated")
    result: dict[str, object] = {}
    for key, value in _native_pairs(path):
        if key in ignored:
            finite_number(value, key)
            continue
        if key in result:
            raise EvaluationFailure("measurement_failed", f"duplicate native metrics key: {key}")
        result[key] = value
    return result


def parse_route_metrics(path: Path) -> dict[str, object]:
    """Parse complete DRT passes, including source-defined post-route antenna repairs.

    Pinned FlexDR::end emits ordered (DRC, wirelength) iteration pairs, followed by
    five summary fields. ORFS detail_route.tcl can call DRT up to six times; each
    new pass resets iteration to one. No summary is accepted without its pass.
    """
    pairs = _native_pairs(path)
    passes: list[dict[str, int]] = []
    unique: set[str] = set()
    index = 0
    while index < len(pairs):
        key, value = pairs[index]
        if key != f"{_ROUTE_PREFIX}drc_errors__iter:1":
            if key.startswith((_ROUTE_PREFIX + "drc_errors", _ROUTE_PREFIX + "wirelength__iter:")) or key in {
                _ROUTE_PREFIX + field for field in _ROUTE_SUMMARY
            }:
                raise EvaluationFailure("measurement_failed", "routing pass lacks a valid iteration reset")
            if key in _ROUTE_REPEATED_DIAGNOSTICS:
                _count({key: value}, key)
            elif key in unique:
                raise EvaluationFailure("measurement_failed", f"duplicate native metrics key: {key}")
            unique.add(key)
            index += 1
            continue
        if len(passes) >= 6:
            raise EvaluationFailure("measurement_failed", "too many routing passes for the pinned antenna-repair loop")
        iteration = 1
        while index < len(pairs) and _ROUTE_ITERATION.fullmatch(pairs[index][0]):
            expected = (f"{_ROUTE_PREFIX}drc_errors__iter:{iteration}",
                        f"{_ROUTE_PREFIX}wirelength__iter:{iteration}")
            if index + 1 >= len(pairs) or tuple(key for key, _ in pairs[index:index + 2]) != expected:
                raise EvaluationFailure("measurement_failed", "incomplete or non-sequential routing iteration")
            for key, value in pairs[index:index + 2]:
                _count({key: value}, key)
            index += 2
            iteration += 1
        expected_summary = tuple(_ROUTE_PREFIX + field for field in _ROUTE_SUMMARY)
        summary_pairs = pairs[index:index + len(expected_summary)]
        if tuple(key for key, _ in summary_pairs) != expected_summary:
            raise EvaluationFailure("measurement_failed", "incomplete or malformed final routing-pass summary")
        summary = {field: _count({key: value}, key)
                   for field, (key, value) in zip(_ROUTE_SUMMARY, summary_pairs, strict=True)}
        summary["iterations"] = iteration - 1
        passes.append(summary)
        index += len(expected_summary)
    if not passes:
        raise EvaluationFailure("measurement_failed", "no complete native routing pass")
    return {"final_router_drc_count": passes[-1]["drc_errors"], "routing_passes": passes}


def _precise_metric(raw: Mapping[str, object], key: str) -> float:
    """Read a %.17g string metric that bypasses OpenROAD's shorter float JSON output."""
    value = raw.get(key)
    if type(value) is not str or len(value) > 64:
        raise MetricError(f"missing or invalid precise metric: {key}")
    try:
        number = float(value)
    except ValueError as exc:
        raise MetricError(f"invalid precise metric: {key}") from exc
    return finite_number(number, key, positive=True)


def _tool_settings(config: Mapping[str, object], work_dir: Path, options: EvaluatorConfig) -> dict[str, str]:
    sdc_file = work_dir / "profile.sdc" if options.profile == "final" else options.sdc_file
    design_config = (
        work_dir / "config.mk"
        if options.profile == "final" and options.rtl_parameters
        else options.orfs_root / "flow/designs/sky130hd/ibex/config.mk"
    )
    settings = {
        "DESIGN_CONFIG": str(design_config),
        "SDC_FILE": str(sdc_file),
        "FLOW_HOME": str(options.orfs_root / "flow"),
        "WORK_HOME": str(work_dir),
        "FLOW_VARIANT": FLOW_VARIANT,
        "OPENROAD_EXE": str(options.openroad),
        "YOSYS_EXE": str(options.yosys),
        "KLAYOUT_CMD": str(options.klayout),
        "NUM_CORES": str(options.threads),
        "SHELL": "/bin/bash",
        "OR_SEED": str(options.eda_seed),
        "FASTROUTE_TCL": str(work_dir / "fastroute.tcl"),
        "CTS_ARGS": ("-sink_clustering_enable -balance_levels "
                     f"-sink_clustering_size {config['CTS_CLUSTER_SIZE']} "
                     f"-sink_clustering_max_diameter {config['CTS_CLUSTER_DIAMETER']}"),
        "REMOVE_ABC_BUFFERS": "1",
        "GENERATE_ARTIFACTS_ON_FAILURE": "0",
        "PRIVATE_DIR": str(work_dir / "empty_private"),
    }
    for key, value in config.items():
        if key not in {"FR_LAYER_ADJUST", "CTS_CLUSTER_SIZE", "CTS_CLUSTER_DIAMETER"}:
            settings[key] = str(int(value)) if isinstance(value, bool) else str(value)
    return settings


def _run_supervised(
    argv: list[str], cwd: Path, environment: dict[str, str], log_path: Path,
    deadline: float, cancel_event: threading.Event | None,
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise EvaluationFailure("cancelled", "job cancelled before command launch")
    if time.monotonic() >= deadline:
        raise EvaluationFailure("timeout", "job deadline reached")
    result_path = log_path.with_suffix(log_path.suffix + ".supervisor.json")
    request = {"argv": argv, "cwd": str(cwd), "env": environment, "deadline": deadline,
               "result_path": str(result_path)}
    cancelled = False
    with log_path.open("xb") as log:
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", _SUPERVISOR], stdin=subprocess.PIPE,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True,
        )
        try:
            assert process.stdin is not None
            process.stdin.write(json.dumps(request, allow_nan=False).encode("utf-8") + b"\n")
            process.stdin.flush()
            while process.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    process.stdin.close()
                    break
                if time.monotonic() >= deadline + 2.0:
                    os.killpg(process.pid, signal.SIGTERM)
                    break
                time.sleep(0.05)
            try:
                code = process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise EvaluationFailure("evaluator_error", "trusted job supervisor did not stop")
        finally:
            if process.stdin is not None:
                process.stdin.close()
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=2.0)
    if code:
        raise EvaluationFailure("evaluator_error", f"trusted job supervisor exited with code {code}")
    try:
        result = _json_object(result_path)
    except EvaluationFailure as exc:
        raise EvaluationFailure("evaluator_error", "trusted job supervisor did not produce a valid result") from exc
    if (set(result) != {"reason", "returncode"}
            or type(result["reason"]) is not str
            or result["reason"] not in {"exited", "timeout", "cancelled"}
            or type(result["returncode"]) is not int):
        raise EvaluationFailure("evaluator_error", "trusted job supervisor result has an invalid schema")
    if cancelled or result["reason"] == "cancelled":
        raise EvaluationFailure("cancelled", "job cancelled")
    if result["reason"] == "timeout" or time.monotonic() > deadline:
        raise EvaluationFailure("timeout", "job deadline reached")
    if result["returncode"]:
        raise EvaluationFailure("tool_failed", f"EDA command exited with code {result['returncode']}")


def _require_trusted_file(path: Path, *, executable: bool = False) -> None:
    required_access = os.R_OK | (os.X_OK if executable else 0)
    information = path.stat()
    if (not stat.S_ISREG(information.st_mode) or information.st_size == 0
            or not os.access(path, required_access)):
        raise EvaluationFailure("evaluator_error", f"trusted resource is unavailable: {path}")


def _prepare_work_dir(work_dir: Path, options: EvaluatorConfig) -> tuple[Path, dict[str, str]]:
    for path in (work_dir, options.orfs_root, options.openroad, options.yosys, options.klayout,
                 options.make, options.manifest, options.sdc_file):
        if not path.is_absolute() or not _SAFE_PATH.fullmatch(str(path)):
            raise EvaluationFailure("evaluator_error", "trusted tool/job paths must be simple absolute paths")
    if (type(options.threads) is not int or not 1 <= options.threads <= 64
            or type(options.eda_seed) is not int or options.eda_seed < 0
            or options.profile not in VALID_PROFILES
            or type(options.clock_period_ns) not in {int, float}
            or not math.isfinite(options.clock_period_ns) or options.clock_period_ns <= 0
            or type(options.clk_io_pct) not in {int, float}
            or not math.isfinite(options.clk_io_pct) or not 0 < options.clk_io_pct < 1
            or (options.rtl_parameters is not None and not isinstance(options.rtl_parameters, Mapping))):
        raise EvaluationFailure("evaluator_error", "unexpected EDA resource, seed, or profile policy")
    try:
        manifest = _json_object(options.manifest)
    except EvaluationFailure as exc:
        raise EvaluationFailure("evaluator_error", "trusted toolchain manifest is unavailable or invalid") from exc
    source = manifest.get("orfs")
    if not isinstance(source, dict) or source.get("commit") != ORFS_COMMIT:
        raise EvaluationFailure("evaluator_error", "toolchain manifest has the wrong ORFS source pin")
    design = manifest.get("design")
    fixed_sdc = design.get("fixed_sdc") if isinstance(design, dict) else None
    if (not isinstance(fixed_sdc, dict)
            or design.get("clock_period_ns") != FIXED_CLOCK_PERIOD_NS
            or fixed_sdc.get("clock_period_ns") != FIXED_CLOCK_PERIOD_NS
            or fixed_sdc.get("path") != str(options.sdc_file)):
        raise EvaluationFailure("evaluator_error", "toolchain manifest has a different fixed SDC recipe")
    _require_trusted_file(options.sdc_file)
    sdc_bytes = options.sdc_file.read_bytes()
    if hashlib.sha256(sdc_bytes).hexdigest() != fixed_sdc.get("sha256"):
        raise EvaluationFailure("evaluator_error", "fixed SDC hash differs from the toolchain manifest")
    for path in (options.make, options.openroad, options.yosys, options.klayout, Path("/bin/bash")):
        _require_trusted_file(path, executable=True)
    for relative in _FLOW_INPUTS:
        _require_trusted_file(options.orfs_root / "flow" / relative)
    derived_sdc: bytes | None = None
    derived_rtl: bytes | None = None
    derived_config_mk: bytes | None = None
    if options.profile == "feedback":
        if (options.clock_period_ns != FIXED_CLOCK_PERIOD_NS
                or options.clk_io_pct != FIXED_CLK_IO_PCT
                or options.rtl_parameters):
            raise EvaluationFailure("evaluator_error", "feedback profile must use the fixed public recipe")
    else:
        if (options.clock_period_ns == FIXED_CLOCK_PERIOD_NS
                and options.clk_io_pct == FIXED_CLK_IO_PCT
                and not options.rtl_parameters):
            raise EvaluationFailure("evaluator_error", "final profile must differ from the public feedback profile")
        old_period = f"set clk_period {FIXED_CLOCK_PERIOD_NS}\n".encode("utf-8")
        old_io_pct = f"set clk_io_pct {FIXED_CLK_IO_PCT}\n".encode("utf-8")
        if sdc_bytes.count(old_period) != 1 or sdc_bytes.count(old_io_pct) != 1:
            raise EvaluationFailure("evaluator_error", "cannot derive final profile SDC from base constraint")
        derived_sdc = sdc_bytes.replace(
            old_period, f"set clk_period {options.clock_period_ns}\n".encode("utf-8"), 1
        ).replace(
            old_io_pct, f"set clk_io_pct {options.clk_io_pct}\n".encode("utf-8"), 1
        )
        if options.rtl_parameters:
            rtl_text = (options.orfs_root / "flow/designs/src/ibex/ibex_core.v").read_text(encoding="utf-8")
            for param_name, param_value in options.rtl_parameters.items():
                if (type(param_name) is not str
                        or not _RTL_PARAM_NAME.fullmatch(param_name)
                        or type(param_value) is not str
                        or not _RTL_PARAM_VALUE.fullmatch(param_value)):
                    raise EvaluationFailure("evaluator_error", f"unsupported RTL parameter override: {param_name!r}")
                pattern = re.compile(
                    rf"(^\s*parameter\s+(?:\[[^\]]+\]\s+|integer\s+){re.escape(param_name)}\s*=\s*)[^;]+;",
                    re.MULTILINE,
                )
                rtl_text, count = pattern.subn(lambda m: f"{m.group(1)}{param_value};", rtl_text)
                if count != 1:
                    raise EvaluationFailure("evaluator_error", f"cannot derive final profile RTL parameter: {param_name}")
            derived_rtl = rtl_text.encode("utf-8")
            config_mk_bytes = (options.orfs_root / "flow/designs/sky130hd/ibex/config.mk").read_bytes()
            old_rtl_ref = b"./designs/src/$(DESIGN_NICKNAME)/ibex_core.v"
            if config_mk_bytes.count(old_rtl_ref) != 1:
                raise EvaluationFailure("evaluator_error", "cannot derive final profile config.mk from base config")
            derived_config_mk = config_mk_bytes.replace(
                old_rtl_ref, str(work_dir / "ibex_core.v").encode("utf-8"), 1
            )
    if work_dir.is_symlink() or work_dir.resolve() != work_dir.absolute():
        raise EvaluationFailure("evaluator_error", "job directory must not traverse symbolic links")
    work_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(work_dir.iterdir()):
        raise EvaluationFailure("evaluator_error", "a candidate requires an empty private job directory")
    work_dir.chmod(0o700)
    if derived_sdc is not None:
        (work_dir / "profile.sdc").write_bytes(derived_sdc)
    if derived_rtl is not None:
        (work_dir / "ibex_core.v").write_bytes(derived_rtl)
    if derived_config_mk is not None:
        (work_dir / "config.mk").write_bytes(derived_config_mk)
    flow_view = work_dir / "flow_view"
    flow_view.mkdir()
    for name in ("designs", "platforms", "scripts", "util", "test"):
        source_dir = options.orfs_root / "flow" / name
        if not source_dir.is_dir() or not os.access(source_dir, os.R_OK | os.X_OK):
            raise EvaluationFailure("evaluator_error", f"trusted flow directory is unavailable: {name}")
        (flow_view / name).symlink_to(source_dir, target_is_directory=True)
    environment = {
        "PATH": ":".join((str(options.openroad.parent), str(options.yosys.parent), "/usr/local/bin", "/usr/bin", "/bin")),
        "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TZ": "UTC",
        "QT_QPA_PLATFORM": "offscreen", "OMP_NUM_THREADS": str(options.threads),
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "KLAYOUT_HOME": str(work_dir / "klayout_home"),
        "TASK_CLOCK_PERIOD_NS": str(options.clock_period_ns),
    }
    return flow_view, environment


def run_candidate(
    config: Mapping[str, object], fidelity: str, work_dir: Path, deadline: float,
    evaluator_config: EvaluatorConfig, *, cancel_event: threading.Event | None = None,
) -> dict[str, object]:
    """Run one real EDA job; deadline is an absolute time.monotonic() deadline.

    Each call starts from fixed RTL in an empty private directory. The caller owns admission,
    total budgets, caching, and the trusted ledger. A supervisor kills tool descendants if the
    caller dies or its lifeline closes. Failed/partial results never carry objective values.
    """
    started = time.monotonic()
    record: dict[str, object] = {
        "status": "evaluator_error", "fidelity": fidelity, "config_hash": "",
        "metrics": None, "checks": {}, "diagnostics": {}, "wall_sec": 0.0,
    }
    checks: dict[str, bool] = {}
    diagnostics: dict[str, object] = {}
    try:
        if fidelity not in {"post_route", "grt"} or not math.isfinite(deadline):
            raise EvaluationFailure("invalid_request", "unsupported fidelity or deadline")
        try:
            domain = evaluator_config.domain if evaluator_config.domain is not None else load_domain()
        except DomainError as exc:
            raise EvaluationFailure("evaluator_error", "trusted parameter domain is invalid") from exc
        canonical = canonicalize(config, domain)
        record["config_hash"] = configuration_key(canonical, domain)
        if cancel_event is not None and cancel_event.is_set():
            raise EvaluationFailure("cancelled", "job cancelled before launch")
        flow_view, environment = _prepare_work_dir(work_dir, evaluator_config)
        fastroute = (
            f"set_global_routing_layer_adjustment $::env(MIN_ROUTING_LAYER)-$::env(MAX_ROUTING_LAYER) {canonical['FR_LAYER_ADJUST']}\n"
            "set_routing_layers -clock $::env(MIN_CLK_ROUTING_LAYER)-$::env(MAX_ROUTING_LAYER)\n"
            "set_routing_layers -signal $::env(MIN_ROUTING_LAYER)-$::env(MAX_ROUTING_LAYER)\n"
        )
        (work_dir / "fastroute.tcl").write_text(fastroute, encoding="utf-8")
        settings = _tool_settings(canonical, work_dir, evaluator_config)
        base_command = [str(evaluator_config.make), "--no-print-directory", "-f", str(evaluator_config.orfs_root / "flow/Makefile")]
        base_command += [f"{name}={value}" for name, value in sorted(settings.items())]
        stage = "finish" if fidelity == "post_route" else "grt"
        _run_supervised(base_command + [stage], flow_view, environment, work_dir / "flow.log", deadline, cancel_event)
        relative = Path("sky130hd/ibex") / FLOW_VARIANT
        logs, reports, results = (work_dir / name / relative for name in ("logs", "reports", "results"))
        if fidelity == "grt":
            raw = parse_native_stage_metrics(logs / "5_1_grt.json", "globalroute")
            _read_regular(results / "5_1_grt.odb", 512 * 1024 * 1024)
            metrics = parse_objectives(raw, "globalroute", clock_period_ns=evaluator_config.clock_period_ns)
            checks["global_route_completed"] = True
        else:
            for name in ("6_final.gds", "6_final.odb", "6_final.def", "6_final.v", "6_final.sdc"):
                _read_regular(results / name, 512 * 1024 * 1024)
            checks["full_flow_completed"] = True
            spef = _read_regular(results / "6_final.spef", 512 * 1024 * 1024)
            checks["extracted_parasitics"] = (
                re.search(rb'^\*DESIGN\s+"?ibex_core"?\s*$', spef, re.MULTILINE) is not None
                and b"*D_NET " in spef
            )
            if not checks["extracted_parasitics"]:
                raise EvaluationFailure("measurement_failed", "expected extracted SPEF is absent or invalid")
            route = parse_route_metrics(logs / "5_2_route.json")
            drc_count = _count(route, "final_router_drc_count")
            diagnostics["routing_passes"] = route["routing_passes"]
            diagnostics["router_drc_count"] = drc_count
            checks["router_drc_clean"] = drc_count == 0
            if drc_count:
                raise EvaluationFailure("drc_failed", "detailed router reports design-rule violations")
            _run_supervised(base_command + ["drc"], flow_view, environment, work_dir / "drc.log", deadline, cancel_event)
            klayout_count = parse_klayout_drc(reports / "6_drc.lyrdb")
            diagnostics["klayout_drc_count"] = klayout_count
            diagnostics["klayout_drc_scope"] = "pinned SKY130HD BEOL and off-grid deck; FEOL disabled"
            checks["klayout_drc_clean"] = klayout_count == 0
            if klayout_count:
                raise EvaluationFailure("drc_failed", "KLayout reports violations in the fixed deck")
            audit_path = work_dir / "audit.tcl"
            audit_path.write_text(_AUDIT_TCL, encoding="utf-8")
            audit_metrics = work_dir / "audit_metrics.json"
            _run_supervised(
                base_command + ["run", f"RUN_SCRIPT={audit_path}", f"OR_ARGS=-metrics {audit_metrics}"],
                flow_view, environment, work_dir / "audit.log", deadline, cancel_event,
            )
            raw = _json_object(audit_metrics)
            if raw.get("audit__time_units") != "ns":
                raise EvaluationFailure("measurement_failed", "the pinned platform must report nanoseconds")
            checks["fixed_clock"] = _count(raw, "audit__fixed_clock_verified") == 1
            diagnostics["clock_period_ns"] = finite_number(raw.get("audit__clock_period"), "clock period", positive=True)
            diagnostics["clock_period_observed_ns"] = _precise_metric(raw, "audit__clock_period_observed_ns_exact")
            diagnostics["clock_period_native_s"] = _precise_metric(raw, "audit__clock_period_native_s_exact")
            missing = _count(raw, "audit__missing_signal_wires")
            disconnected = _count(raw, "audit__disconnected_signal_nets")
            signal_nets = _count(raw, "audit__signal_nets")
            antenna = _count(raw, "audit__antenna_violations")
            diagnostics.update(missing_signal_wires=missing, disconnected_signal_nets=disconnected, antenna_violations=antenna)
            checks["signal_wires_present"] = missing == 0 and disconnected == 0 and signal_nets > 0
            checks["antenna_clean"] = antenna == 0
            if not checks["signal_wires_present"]:
                raise EvaluationFailure("route_incomplete", "final database has missing or flagged disconnected signal wiring")
            if antenna:
                raise EvaluationFailure("antenna_failed", "final antenna check failed")
            if not checks["fixed_clock"]:
                raise EvaluationFailure("measurement_failed", "fixed timing constraints changed")
            metrics = parse_objectives(raw, "audit", clock_period_ns=evaluator_config.clock_period_ns)
            diagnostics["hold_worst_slack_ns"] = finite_number(raw.get("audit__timing__hold__ws"), "hold slack")
            for name in ("max_slew", "max_cap", "max_fanout", "setup_violation_count", "hold_violation_count"):
                diagnostics[name] = _count(raw, f"audit__timing__drv__{name}")
            checks["hold_clean"] = diagnostics["hold_violation_count"] == 0
            if not checks["hold_clean"]:
                raise EvaluationFailure("hold_failed", "fixed-corner OpenSTA reports hold-violating endpoints")
            diagnostics["spef_sha256"] = hashlib.sha256(spef).hexdigest()
        if cancel_event is not None and cancel_event.is_set():
            raise EvaluationFailure("cancelled", "job cancelled before measurement acceptance")
        if time.monotonic() > deadline:
            raise EvaluationFailure("timeout", "measurement finished after the job deadline")
        record.update(status="ok", metrics=metrics)
    except EvaluationFailure as exc:
        record.update(status=exc.status, error=str(exc))
    except DomainError as exc:
        record.update(status="invalid_config", error=str(exc))
    except MetricError as exc:
        record.update(status="measurement_failed", error=str(exc))
    except OSError as exc:
        record.update(status="evaluator_error", error=f"{type(exc).__name__}: {exc.strerror}")
    finally:
        record.update(checks=checks, diagnostics=diagnostics, wall_sec=time.monotonic() - started)
    return record
