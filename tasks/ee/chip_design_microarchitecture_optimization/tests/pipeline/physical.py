"""Validate trusted physical artifacts before exposing costs to the scorer.

The caller owns the output directory and supplies the actual flow exit code
and an independently certified link count. Candidate-provided reports are
never inputs to this function. Release calibration is still required.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from .step_3_scorer import Point


@dataclass(frozen=True)
class PhysicalAudit:
    costs: Point | None
    failures: tuple[str, ...]
    measurements: dict


def klayout_violations(path: Path, *, expected_categories: list[str] | None = None) -> tuple[int, int]:
    """Read the report database, counting items rather than geometry values."""
    root = ET.parse(path).getroot()
    if root.tag != "report-database":
        raise ValueError("Expected a KLayout report database")
    categories = root.find("categories")
    items = root.find("items")
    if categories is None or items is None:
        raise ValueError("Incomplete KLayout report database")
    names = [category.findtext("name") for category in categories.iter("category")]
    rules = len(names)
    if rules == 0:
        raise ValueError("KLayout report contains no rule categories")
    if expected_categories is not None:
        if (not expected_categories or any(not isinstance(name, str) or not name
                                           for name in expected_categories)
                or len(expected_categories) != len(set(expected_categories))):
            raise ValueError("Invalid expected KLayout rule inventory")
        if any(not isinstance(name, str) for name in names) or sorted(names) != sorted(expected_categories):
            raise ValueError("KLayout report rule inventory differs from the frozen scope")
    if any(item.tag != "item" for item in items):
        raise ValueError("Unexpected KLayout report item")
    return len(items), rules


def audit_point(directory: Path, *, flow_exit_code: int | None,
                certified_link_bits: int | None) -> PhysicalAudit:
    """Fail closed on incomplete flows, failed checks, or unverified link cost."""
    failures: list[str] = []
    measurements: dict = {}
    relative = Path("asap7/floo_synth_nw_2tiles/pilot")
    reports = directory / "reports" / relative
    results = directory / "results" / relative

    def reject(condition: bool, reason: str) -> None:
        if condition:
            failures.append(reason)

    def read_json(path: Path) -> dict:
        result = json.loads(path.read_text())
        if not isinstance(result, dict):
            raise ValueError(f"Expected an object: {path.name}")
        return result

    reject(type(flow_exit_code) is not int or flow_exit_code != 0,
           "The complete physical flow did not exit successfully")
    reject(type(certified_link_bits) is not int or certified_link_bits <= 0,
           "Independent link-bit accounting is absent or invalid")
    try:
        identity = read_json(directory / "source_identity.json")
        config = identity["physical_config"]
        if not isinstance(config, dict) or not {"config.mk", "constraint.sdc"} <= config.keys():
            raise ValueError("Missing physical configuration manifest")
        for relative_path, expected_hash in config.items():
            path = Path(relative_path)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Invalid physical configuration path")
            actual = hashlib.sha256((directory / path).read_bytes()).hexdigest()
            reject(actual != expected_hash, f"Physical configuration changed: {path}")
        expected_categories = None
        if identity.get("klayout_scope") == "lef-route-geometry":
            required = {"physical/klayout_scope.json", "physical/route_geometry.lydrc",
                        "physical/route_geometry.py"}
            if not required <= config.keys():
                raise ValueError("Missing frozen KLayout scope files")
            scope = read_json(directory / "physical/klayout_scope.json")
            if (scope.get("name") != "lef-route-geometry"
                    or scope.get("deck_sha256") != config["physical/route_geometry.lydrc"]
                    or scope.get("generator_sha256") != config["physical/route_geometry.py"]):
                raise ValueError("KLayout scope identity does not match its immutable inputs")
            expected_categories = scope.get("categories")
            if not isinstance(expected_categories, list) or len(expected_categories) != 46:
                raise ValueError("Incomplete frozen routing-geometry rule inventory")
        link = read_json(reports / "task_link_measurements.json")
        directions = link.get("directions")
        if (link.get("stage") != "post_synthesis_pre_repair"
                or type(link.get("link_bits")) is not int or link["link_bits"] <= 0
                or not isinstance(directions, list) or len(directions) != 2
                or any(type(value) is not int or value < 0 for value in directions)
                or sum(directions) != link["link_bits"]):
            raise ValueError("Invalid pre-repair link measurement")
        reject(link["link_bits"] != certified_link_bits,
               "Link measurement does not match the independently certified boundary")
        measurements.update(link_bits=link["link_bits"], link_directions=directions)
        for name in ("6_final.odb", "6_final.v", "6_final.sdc", "6_final.def",
                     "6_final.spef", "6_final.gds"):
            reject((results / name).stat().st_size == 0, f"Empty final artifact: {name}")
        route = read_json(reports / "task_detailed_route.json")
        reject(route.get("stage") != "detailed_route", "Missing detailed-route stage identity")
        reject(type(route.get("drc_errors")) is not int or route["drc_errors"] != 0,
               "Detailed-router DRC did not pass")
        for field in ("all_nets_routed", "placement_ok", "geometry_ok"):
            reject(route.get(field) is not True, f"Detailed-route check failed: {field}")
        count, rules = klayout_violations(reports / "6_drc.lyrdb",
                                         expected_categories=expected_categories)
        measurements.update(klayout_drc_items=count, klayout_rule_categories=rules)
        reject(count != 0, "KLayout rule-deck violations remain")

        raw = read_json(reports / "task_physical_measurements.json")
        measurements.update(raw)
        reject(raw.get("parasitics") != "rcx", "Detailed-route RCX parasitics are required")
        for field in ("timing_constraints_ok", "all_nets_routed"):
            reject(raw.get(field) is not True, f"Final check failed: {field}")
        for field in ("area_um2", "delay_ps", "setup_slack_ps", "hold_slack_ps"):
            value = raw.get(field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Invalid physical measurement: {field}")
        reject(raw["area_um2"] <= 0 or raw["delay_ps"] <= 0, "Costs must be positive")
        # No rounded text-report slack or implicit tolerance changes acceptance.
        reject(raw["setup_slack_ps"] < 0, "Setup timing failed, including constrained IO")
        reject(raw["hold_slack_ps"] < 0, "Hold timing failed, including constrained IO")
        reject(type(raw.get("counted_standard_cells")) is not int
               or raw["counted_standard_cells"] <= 0, "No implemented standard cells")
    except (OSError, ValueError, KeyError, TypeError, ET.ParseError) as error:
        failures.append(f"Incomplete or malformed physical evidence: {error}")
    costs = None if failures else (
        float(measurements["area_um2"]), float(measurements["delay_ps"]),
        float(certified_link_bits),
    )
    return PhysicalAudit(costs, tuple(failures), measurements)
