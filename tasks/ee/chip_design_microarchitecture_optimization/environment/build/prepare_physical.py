"""Prepare the ASAP7 flow for local experiments or trusted evaluation.

Standalone defaults include diagnostic profiles. Use the task instruction's
explicit settings to reproduce evaluation; they are not candidate parameters.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess

from implementation_config import BUILD_MODES, configure_synth_package, select_config
from network_context import create_context, install_context
from rtl_snapshot import redirect_filelist, verify_snapshot
from source_inputs import read_inputs


def replace_once(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError(f"Expected one source anchor: {before}")
    return text.replace(before, after)


def pilot_geometry(width: float, height: float) -> dict:
    """QC-only geometry; preserve the physical 750-um edge-to-edge link gap."""
    if not (100 <= width <= 500 and 100 <= height <= 500):
        raise ValueError("Provisional router dimensions must lie in [100, 500] um")
    right_start = 5 + width + 750
    return {
        "router_width_um": width, "router_height_um": height,
        "router_region_area_um2": width * height,
        "boxes": ((5, 5, 5 + width, 5 + height),
                  (right_start, 5, right_start + width, 5 + height)),
        "die": (0, 0, 2 * width + 770, height + 10),
        "core": (5, 5, 2 * width + 765, height + 5),
    }


def coordinates(values) -> str:
    return " ".join(f"{value:g}" for value in values)


def configure_geometry_hooks(hooks: Path, geometry: dict, *, pin_layout: str = "legacy") -> None:
    if pin_layout not in {"legacy", "directional"}:
        raise ValueError("Unknown QC pin layout")
    if pin_layout == "directional":
        shutil.copyfile(hooks / "pins_directional.tcl", hooks / "pins.tcl")
    boxes = geometry["boxes"]
    original = "{{5 5 185 315} {935 5 1115 315}}"
    replacement = "{" + " ".join("{" + coordinates(box) + "}" for box in boxes) + "}"
    for name in ("regions.tcl", "align_region_edges.tcl", "check_regions.tcl"):
        path = hooks / name
        path.write_text(replace_once(path.read_text(), original, replacement))
    path = hooks / "pins.tcl"
    text = replace_once(path.read_text(), "{5-185 935-1115}",
                        "{" + " ".join(f"{box[0]:g}-{box[2]:g}" for box in boxes) + "}")
    text = replace_once(text, "${side}:5-315", f"${{side}}:5-{boxes[0][3]:g}")
    if pin_layout == "legacy" and (geometry["router_width_um"], geometry["router_height_um"]) != (180, 310):
        # A shorter outer side has fewer IO slots. Distribute ports by available
        # side length, using the same algorithm for every author/candidate.
        width, height = geometry["router_width_um"], geometry["router_height_um"]
        text = replace_once(text, "set midpoint [expr {$count / 2}]",
                            f"set midpoint [expr {{int($count * {height:g} / {height + 2 * width:g})}}]")
        text = replace_once(text, "set upper [expr {3 * $count / 4}]",
                            "set upper [expr {$midpoint + ($count - $midpoint) / 2}]")
    path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gwaihir", type=Path, default=Path("/work/src/gwaihir"))
    parser.add_argument("--bender", default="/work/tools/bender")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=BUILD_MODES, required=True)
    parser.add_argument("--clock-ps", type=float, default=1000)
    parser.add_argument("--payload-bits", type=int, choices=(512, 256, 128), default=512,
                        help="Payload width; use the task instruction's fixed evaluation profile")
    parser.add_argument("--rtl-snapshot", type=Path, help="Prepared common QC RTL snapshot")
    parser.add_argument("--network-context", type=Path,
                        help="Controller-owned common generated package for both stages")
    parser.add_argument("--router-width-um", type=float, default=180,
                        help="Operator-only floorplan calibration; not a candidate parameter")
    parser.add_argument("--router-height-um", type=float, default=310,
                        help="Operator-only floorplan calibration; not a candidate parameter")
    parser.add_argument("--hold-margin-ps", type=float, default=0,
                        help="Operator-only repair margin; final hold acceptance still requires >=0")
    parser.add_argument("--pdn-file", type=Path,
                        help="Operator-only captured power-grid calibration; not a candidate parameter")
    parser.add_argument("--klayout-scope", choices=("original", "lef-route-geometry"),
                        default="original", help="Operator-only physical-check scope pilot")
    parser.add_argument("--max-routing-layer", choices=("M7", "M9"), default="M7",
                        help="Operator-only signal-layer calibration; not a candidate parameter")
    parser.add_argument("--pin-layout", choices=("legacy", "directional"), default="legacy",
                        help="Operator-only physical-direction pin calibration")
    args = parser.parse_args()
    if args.method == "candidate" and args.rtl_snapshot is None:
        parser.error("Candidate builds require --rtl-snapshot")
    geometry = pilot_geometry(args.router_width_um, args.router_height_um)
    if not 0 <= args.hold_margin_ps <= 200:
        parser.error("Provisional hold repair margin must lie in [0, 200] ps")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = read_inputs(args.gwaihir, args.bender)
    floo = Path(inputs["floo_noc"].strip())
    dependency_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=floo, text=True).strip()
    filelist = inputs["physical"]
    snapshot_identity = None
    if args.rtl_snapshot is not None:
        args.rtl_snapshot = args.rtl_snapshot.resolve()
        snapshot_identity = verify_snapshot(args.rtl_snapshot)
        filelist = redirect_filelist(filelist, floo, args.rtl_snapshot)
        floo = args.rtl_snapshot
    lines = filelist.splitlines()
    includes, defines, sources = [], [], []
    for line in lines:
        if not line.strip():
            continue
        if line.startswith("+incdir+"):
            includes.extend(line.removeprefix("+incdir+").split("+"))
        elif line.startswith("+define+"):
            defines.extend("-D" + s for s in line.removeprefix("+define+").split("+"))
        else:
            sources.append(line)
    implementation = select_config(args.method, floo / "hw/synth/floo_synth_params_pkg.sv")
    rtl_sha256 = None if snapshot_identity is None else snapshot_identity["rtl_sha256"]
    context_root = args.network_context or out / "network_context"
    if args.network_context is None:
        original_package, = re.findall(r'[^"\s]+/floo_gwaihir_noc_pkg\.sv', inputs["simulation"])
        create_context(args.gwaihir, context_root, implementation=implementation,
                       payload_bits=args.payload_bits, rtl_sha256=rtl_sha256,
                       original_package=Path(original_package))
    network_context, method_config = install_context(
        context_root, out, implementation=implementation,
        payload_bits=args.payload_bits, rtl_sha256=rtl_sha256,
    )
    # Compile the generated system types before the evaluator-owned wrapper.
    # The candidate snapshot's original synth wrapper is not a tuning surface.
    parameters = str(floo / "hw/synth/floo_synth_params_pkg.sv")
    if sources.count(parameters) != 1:
        raise ValueError("Expected one captured synthesis parameter package")
    sources.insert(sources.index(parameters), method_config["adapted"])
    for name in ("floo_synth_params_pkg.sv", "floo_synth_nw_2tiles.sv"):
        original = floo / "hw/synth" / name
        if name == "floo_synth_params_pkg.sv":
            text = original.read_text()
            text = configure_synth_package(text, implementation)
            # Keep all wide AXI/package definitions consistent, including the
            # unused VC/chimney packages parsed by the fixed source closure.
            # Only QC selects this instance size; it is not a candidate knob.
            if text.count("DataWidth: 512,") != 2 or text.count("WideDataWidth = 512;") != 1:
                raise ValueError("Unexpected original wide-channel payload configuration")
            text = text.replace("DataWidth: 512,", f"DataWidth: {args.payload_bits},")
            text = text.replace("WideDataWidth = 512;", f"WideDataWidth = {args.payload_bits};")
        else:
            wrapper = Path(__file__).resolve().parent.parent / "physical" / name
            text = wrapper.read_text()
        if sources.count(str(original)) != 1:
            raise ValueError(f"Expected one fixed physical source: {name}")
        target = out / name
        target.write_text(text)
        sources = [str(target) if source == str(original) else source for source in sources]
    sources = list(dict.fromkeys(sources))
    for source in sources:
        if not Path(source).is_file():
            raise FileNotFoundError(source)
    # Slang diagnoses the replicated mask in the unused generic FPU definition.
    # Express the same bitwise mask using a context-sized constant. The one-bit
    # parameter selects all zeroes or all ones in both expressions.
    fpnew_source, = [s for s in sources if s.endswith("/src/fpnew_top.sv")]
    fpnew_copy = out / "fpnew_top.sv"
    fpnew_copy.write_text(replace_once(
        Path(fpnew_source).read_text(),
        "simd_mask_i | ~{NumLanes{EnableSIMDMask}}",
        "simd_mask_i | (EnableSIMDMask ? '0 : '1)",
    ))
    sources = [str(fpnew_copy) if s == fpnew_source else s for s in sources]
    (out / "sources.f").write_text("\n".join([*("+incdir+" + s for s in includes), *sources]) + "\n")
    # Every physical job keeps its own configuration and hook snapshot so a
    # later QC adapter edit cannot change a running implementation.
    hooks = out / "physical"
    shutil.copytree(Path(__file__).resolve().parent.parent / "physical", hooks)
    configure_geometry_hooks(hooks, geometry, pin_layout=args.pin_layout)
    if args.pdn_file is not None:
        shutil.copyfile(args.pdn_file, hooks / "pdn.tcl")
    scope_files = []
    if args.klayout_scope == "lef-route-geometry":
        spec = importlib.util.spec_from_file_location("task_noc_route_geometry", hooks / "route_geometry.py")
        route_geometry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(route_geometry)
        lef = Path("/OpenROAD-flow-scripts/flow/platforms/asap7/lef/asap7_tech_1x_201209.lef")
        rules = route_geometry.rules_from_lef(lef)
        deck = hooks / "route_geometry.lydrc"
        route_geometry.write_deck(deck, rules, threads=8)
        scope = {"name": args.klayout_scope, "release_calibrated": False,
                 "tech_lef_sha256": route_geometry.LEF_SHA256,
                 "generator_sha256": hashlib.sha256((hooks / "route_geometry.py").read_bytes()).hexdigest(),
                 "deck_sha256": hashlib.sha256(deck.read_bytes()).hexdigest(),
                 "categories": route_geometry.categories(rules), "rules": rules,
                 "tile_um": 100, "tile_border_um": 1, "threads": 8}
        (hooks / "klayout_scope.json").write_text(json.dumps(scope, indent=2) + "\n")
        scope_files = [deck, hooks / "klayout_scope.json", hooks / "route_geometry.py"]
    variables = {
        "DESIGN_NAME": "floo_synth_nw_2tiles", "PLATFORM": "asap7",
        "TASK_POSTROUTE_ISOLATED": "1",
        "VERILOG_FILES": " ".join(sources), "VERILOG_INCLUDE_DIRS": " ".join(includes),
        "VERILOG_DEFINES": " ".join(defines), "SYNTH_HDL_FRONTEND": "slang",
        "SYNTH_SLANG_ARGS": "-j 8",
        "YOSYS_FLAGS": "-T",
        "SYNTH_KEEP_MODULES": "floo_nw_router", "SYNTH_HIER_SEPARATOR": "/",
        "SDC_FILE": str(out / "constraint.sdc"), "CORNER": "WC", "ASAP7_USE_VT": "RVT",
        "DIE_AREA": coordinates(geometry["die"]), "CORE_AREA": coordinates(geometry["core"]),
        "HOLD_SLACK_MARGIN": f"{args.hold_margin_ps:g}",
        "PLACE_DENSITY": "0.60", "NUM_CORES": "8",
        "GPL_TIMING_DRIVEN": "1",
        # The pinned default window left residual buffer overlaps. Its stock
        # wider-window legalizer repairs the saved r21 placement; cold complete
        # flows now validate the same options uniformly at every DPL call.
        "DETAIL_PLACEMENT_ARGS": "-site_search_window 40 -row_search_window 20",
        # Provisional QC settings: pinned DPO introduced illegal placements;
        # optional power reports are outside the task and stalled the pilot.
        "ENABLE_DPO": "0", "SKIP_REPORT_METRICS": "1",
        # Static IR analysis invokes the same optional power-activity pass.
        # PDN construction, routing, extraction and physical checks still run.
        "PWR_NETS_VOLTAGES": "", "GND_NETS_VOLTAGES": "",
        "PLACE_PINS_ARGS": "-min_distance 1 -min_distance_in_tracks",
        "POST_SYNTH_TCL": str(hooks / "measure_link.tcl"),
        "POST_FLOORPLAN_TCL": str(hooks / "regions.tcl"),
        "IO_CONSTRAINTS": str(hooks / "pins.tcl"),
        "PRE_GLOBAL_PLACE_TCL": str(hooks / "install_global_region_refresh.tcl"),
        "POST_GLOBAL_PLACE_TCL": str(hooks / "post_global_place.tcl"),
        "POST_RESIZE_TCL": str(hooks / "post_resize.tcl"),
        "PRE_DETAIL_PLACE_TCL": str(hooks / "refresh_regions.tcl"),
        "POST_DETAIL_PLACE_TCL": str(hooks / "check_regions.tcl"),
        "PRE_CTS_TCL": str(hooks / "install_region_legalizer.tcl"),
        "POST_CTS_TCL": str(hooks / "check_regions.tcl"),
        "PRE_GLOBAL_ROUTE_TCL": str(hooks / "install_region_legalizer.tcl"),
        "POST_GLOBAL_ROUTE_TCL": str(hooks / "check_regions.tcl"),
        "POST_DETAIL_ROUTE_TCL": str(hooks / "check_route.tcl"),
        "POST_FINAL_REPORT_TCL": str(hooks / "measure_final.tcl"),
        "FLOW_VARIANT": "pilot", "WORK_HOME": str(out),
    }
    if args.pdn_file is not None:
        variables["PDN_TCL"] = str(hooks / "pdn.tcl")
    if args.max_routing_layer != "M7":
        variables["MAX_ROUTING_LAYER"] = args.max_routing_layer
    if scope_files:
        variables["KLAYOUT_DRC_FILE"] = str(hooks / "route_geometry.lydrc")
    # The platform unconditionally assigns KLAYOUT_DRC_FILE after the design
    # configuration. An explicit make override is required for the QC scope.
    (out / "config.mk").write_text("# Provisional development configuration; not signed.\n" +
        "\n".join(("override " if k == "KLAYOUT_DRC_FILE" else "") + f"export {k} = {v}"
                  for k, v in variables.items()) + "\n")
    period = args.clock_ps
    if not 100 <= period <= 10000:
        raise ValueError("Clock pilot outside the supported ps range")
    (out / "constraint.sdc").write_text(
        f"# ASAP7 Liberty time unit is ps; this pilot is not a frozen clock target.\n"
        f"create_clock -name clk -period {period} [get_ports clk_i]\n"
        "set_clock_uncertainty 20 [get_clocks clk]\n"
        f"set_input_delay {0.2 * period} -clock clk [all_inputs -no_clocks]\n"
        f"set_output_delay {0.2 * period} -clock clk [all_outputs]\n"
        "set_input_transition 20 [all_inputs -no_clocks]\n"
        "set_load 1.0 [all_outputs]\n"
        "set_false_path -from [get_ports rst_ni]\n"
        "set_case_analysis 0 [get_ports test_enable_i]\n"
    )
    identity = {
        "method": args.method, "payload_bits": args.payload_bits,
        "implementation_config": asdict(implementation),
        "network_context": network_context, "method_config": method_config,
        "scaling_pilot": args.payload_bits != 512, "clock_ps": period, "corner": "WC",
        "gpl_timing_driven": True,
        "geometry": geometry, "hold_repair_margin_ps": args.hold_margin_ps,
        "pdn_override_sha256": (hashlib.sha256((hooks / "pdn.tcl").read_bytes()).hexdigest()
                                if args.pdn_file is not None else None),
        "klayout_scope": args.klayout_scope, "pin_layout": args.pin_layout,
        "max_routing_layer": args.max_routing_layer,
        "region_gap_um": 750, "release_calibrated": False,
        "floo_commit": dependency_commit,
        "rtl_snapshot": snapshot_identity,
        "bender_lock_sha256": hashlib.sha256((args.gwaihir / "Bender.lock").read_bytes()).hexdigest(),
        "compatibility_sources": {str(fpnew_copy): fpnew_source},
        "sources": {source: hashlib.sha256(Path(source).read_bytes()).hexdigest() for source in sources},
        "physical_config": {
            str(path.relative_to(out)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [out / "config.mk", out / "constraint.sdc", *sorted(hooks.glob("*.tcl")),
                         *scope_files]
        },
    }
    (out / "source_identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps({"config": str(out / "config.mk"), "method": args.method,
                      "source_files": len(sources), "clock_ps": period,
                      "payload_bits": args.payload_bits}))


if __name__ == "__main__":
    main()
