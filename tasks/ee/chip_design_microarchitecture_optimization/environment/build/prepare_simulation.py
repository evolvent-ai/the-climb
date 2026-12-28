"""Compile the author's complete Gwaihir testbench with Verilator."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from implementation_config import BUILD_MODES, configure_system_router, select_config
from network_context import create_context, install_context
from rtl_snapshot import redirect_filelist, retain_floo_definitions, verify_snapshot
from source_inputs import TARGETS, read_inputs


def save_adaptation(source: Path, output: Path, text: str) -> dict:
    original = source.read_text()
    output.write_text(text)
    output.with_suffix(output.suffix + ".patch").write_text("".join(difflib.unified_diff(
        original.splitlines(True), text.splitlines(True), fromfile=str(source), tofile=str(output),
    )))
    return {"source": str(source), "adapted": str(output),
            "original_sha256": hashlib.sha256(original.encode()).hexdigest(),
            "adapted_sha256": hashlib.sha256(text.encode()).hexdigest()}


def adapt_cluster_width(root: Path, output: Path, source: Path | None = None,
                        *, payload_bits: int = 256) -> dict:
    """Keep the original 512-bit compute endpoint at a scaled NoC boundary.

    Snitch's original DCA fork requires eight 64-bit lanes. Scaling that
    endpoint itself violates its startup assertion. Only the chimney's AXI
    interfaces are converted, using the locked upstream AXI implementation.
    """
    if type(payload_bits) is not int or payload_bits not in (128, 256):
        raise ValueError("The scaled cluster boundary must be 128 or 256 bits")
    source = source or root / "hw/cluster_tile.sv"
    text = source.read_text()
    config = (root / "cfg/snitch_cluster.json").read_text()
    for expected in ("dma_data_width: 512,", "dca_data_width: 512,",
                     "dma_axi_req_fifo_depth: 24,"):
        if config.count(expected) != 1:
            raise ValueError(f"Unexpected original Snitch setting: {expected}")
    anchor = "  snitch_cluster_pkg::wide_in_resp_t    cluster_wide_in_rsp;"
    if text.count(anchor) != 1:
        raise ValueError("Unexpected cluster wide-interface declarations")
    adapter = Path(__file__).resolve().parent.parent / "simulation/cluster_width_adapter.svh"
    copied_adapter = output / adapter.name
    copied_adapter.write_bytes(adapter.read_bytes())
    text = text.replace(anchor, anchor + '\n\n  `include "cluster_width_adapter.svh"')
    # Restrict replacements to the chimney instance. The actual Snitch
    # wrapper and all its 512-bit connections remain byte-identical.
    chimney_start = text.index("  floo_nw_chimney #(")
    chimney_end = text.index("\n  );", chimney_start) + len("\n  );")
    chimney = text[chimney_start:chimney_end]
    for direction in ("in", "out"):
        for suffix in ("req_t", "resp_t"):
            before = f"snitch_cluster_pkg::wide_{direction}_{suffix}"
            if chimney.count(before) != 1:
                raise ValueError(f"Unexpected chimney AXI type: {before}")
            chimney = chimney.replace(before, f"task_noc_wide_{direction}_{suffix}")
        for channel in ("req", "rsp"):
            before = f"cluster_wide_{direction}_{channel}"
            if chimney.count(before) != 1:
                raise ValueError(f"Unexpected chimney AXI connection: {before}")
            chimney = chimney.replace(before, f"task_noc_wide_{direction}_{channel}")
    text = text[:chimney_start] + chimney + text[chimney_end:]
    # DCA operations act independently on 64-bit lanes. Explicitly pad the
    # unused upper lanes with zeros and select the active lower results.
    # Original fork/join handshakes, operation decode and all eight FPUs stay.
    for operand in ("operand1", "operand2"):
        before = f"= offload_wide_req.req.{operand};"
        if text.count(before) != 4:
            raise ValueError(f"Unexpected DCA operand mapping: {operand}")
        text = text.replace(before,
            f"= snitch_cluster_pkg::data_dma_t'(offload_wide_req.req.{operand});")
    before = "= offload_dca_rsp.p.result;"
    if text.count(before) != 1:
        raise ValueError("Unexpected DCA result mapping")
    text = text.replace(before,
        "= floo_gwaihir_noc_pkg::floo_wide_red_data_t'(offload_dca_rsp.p.result);")
    identity = save_adaptation(source, output / "cluster_tile.sv", text)
    identity.update(endpoint_payload_bits=512, noc_payload_bits=payload_bits,
                    adapter_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),
                    original_cluster_retained=True, original_assertions_retained=True,
                    dca_lane_mapping=f"lower {payload_bits // 64} original 64-bit lanes; upper operands zero-filled",
                    validation="experimental; full original regression and Q7 acceptance required")
    return identity


def adapt_cheshire(source: Path, output: Path) -> dict:
    """Match the locked non-virtual CLIC interface; Gwaihir leaves CLIC disabled."""
    original = source.read_text()
    text = original
    fields = ("VSCLIC", "N_VSCTXTS", "VSPRIO", "VSPRIO_W", "irq_v_o", "irq_vsid_o")
    for field in fields:
        lines = [line for line in text.splitlines(True) if line.lstrip().startswith("." + field + " ")]
        if len(lines) != 1:
            raise ValueError(f"Unexpected Cheshire CLIC field: {field}")
        text = text.replace(lines[0], "")
    text = text.replace(".USCLIC      ( 0 ),", ".USCLIC      ( 0 )")
    marker = "      clic #("
    if text.count(marker) != 1:
        raise ValueError("Unexpected Cheshire CLIC instance")
    text = text.replace(marker,
        "      // Compatibility with the author's locked, non-virtual CLIC.\n"
        "      initial assert (!Cfg.ClicVsclic && !Cfg.ClicVsprio)\n"
        "        else $fatal(1, \"Virtual CLIC is outside the frozen Gwaihir configuration\");\n"
        "      assign clic_irq_v = '0;\n"
        "      assign clic_irq_vsid = '0;\n\n" + marker)
    return save_adaptation(source, output, text)


def adapt_jtag(source: Path, output: Path) -> dict:
    """Keep the original LSB-first shifts with consistently typed queues."""
    text = source.read_text()
    replacements = [
        ("logic opcode_unpacked [IrLength];", "logic opcode_unpacked[$];", 1),
        ("{<<{opcode_unpacked}} = opcode;",
         "for (int bit_index = 0; bit_index < IrLength; bit_index++)\n"
         "        opcode_unpacked.push_back(opcode[bit_index]);", 1),
        ("logic read_data [32], write_data [32];", "logic read_data[$], write_data[$];", 2),
        ("logic read_data [DMIWidth], write_data [DMIWidth];",
         "logic read_data[$], write_data[$];", 2),
        ("logic write_data [32];", "logic write_data[$];", 1),
        ("logic write_data [DMIWidth];", "logic write_data[$];", 1),
        ("write_data = '{default: 1'b0};", "repeat (32) write_data.push_back(1'b0);", 1),
        ("{<<{write_data}} = 32'b0;", "repeat (32) write_data.push_back(1'b0);", 1),
        ("{<<{write_data}} = write_data_packed;",
         "write_data.delete();\n"
         "      for (int bit_index = 0; bit_index < $bits(write_data_packed); bit_index++)\n"
         "        write_data.push_back(write_data_packed[bit_index]);", 4),
        ("idcode = {<<{read_data}};",
         "for (int bit_index = 0; bit_index < 32; bit_index++)\n"
         "        idcode[bit_index] = read_data[bit_index];", 1),
        ("data = dm::dtmcs_t'({<<{read_data}});",
         "for (int bit_index = 0; bit_index < $bits(data); bit_index++)\n"
         "        data[bit_index] = read_data[bit_index];", 1),
        ("data_out = {<<{read_data}};",
         "for (int bit_index = 0; bit_index < DMIWidth; bit_index++)\n"
         "        data_out[bit_index] = read_data[bit_index];", 1),
        ("task readwrite_bits(output logic rdata [$], input logic wdata [$], input logic tms_last);",
         "task readwrite_bits(output logic rdata [$], input logic wdata [$], input logic tms_last);\n"
         "      rdata.delete();", 1),
        ("rdata[i] = jtag.tdo;", "rdata.push_back(jtag.tdo);", 1),
    ]
    for before, after, count in replacements:
        if text.count(before) != count:
            raise ValueError(f"Unexpected JTAG adapter anchor: {before}")
        text = text.replace(before, after)
    return save_adaptation(source, output, text)


def adapt_snitch_tracer(source: Path, output: Path) -> dict:
    """Open traces after hierarchical input IDs settle, before the first record."""
    text = source.read_text()
    before = '''  initial begin
    // We need to schedule the assignment into a safe region, otherwise
    // `hart_id_i` won't have a value assigned at the beginning of the first
    // delta cycle.
`ifndef VERILATOR
    #0;
`endif
    $system("mkdir logs -p");
    $sformat(fn, "logs/trace_hart_%05x.dasm", hart_id_i);
    f = $fopen(fn, "w");
    $display("[Tracer] Logging Hart %d to %s", hart_id_i, fn);
  end'''
    if text.count(before) != 1:
        raise ValueError("Unexpected Snitch trace initialization")
    text = text.replace(before, "  bit task_trace_opened = 1'b0;")
    anchor = "    if (rst_ni) begin\n      extras_snitch = '{"
    if text.count(anchor) != 1:
        raise ValueError("Unexpected Snitch trace record block")
    text = text.replace(anchor, '''    if (rst_ni) begin
      if (!task_trace_opened) begin
        $system("mkdir logs -p");
        $sformat(fn, "logs/trace_hart_%05x.dasm", hart_id_i);
        f = $fopen(fn, "w");
        $display("[Tracer] Logging Hart %d to %s", hart_id_i, fn);
        task_trace_opened = 1'b1;
      end
      extras_snitch = '{''')
    return save_adaptation(source, output, text)


def adapt_idma_tracer(source: Path, output: Path) -> dict:
    """Give each DMA its settled hart-based filename before any trace record."""
    text = source.read_text()
    continuation = " \\\n"
    declaration = "        automatic integer tf;" + continuation
    opening = (
        '        tf = $fopen(__out_f, "w");' + continuation
        + '        $display("[iDMA Tracer] Logging %s to %s", `"__backend_inst`", __out_f);'
        + continuation
    )
    edge = "            @(posedge __backend_inst``.clk_i);" + continuation
    if any(text.count(anchor) != 6 for anchor in (declaration, opening, edge)):
        raise ValueError("Unexpected iDMA trace macro definitions")
    text = text.replace(declaration, "        automatic integer tf = 0;" + continuation)
    text = text.replace(opening, "")
    text = text.replace(edge, edge
        + "            if (__backend_inst``.rst_ni && tf == 0) begin" + continuation
        + "        " + opening.replace("\n        ", "\n                ")
        + "            end" + continuation)
    output.parent.mkdir(parents=True, exist_ok=True)
    return save_adaptation(source, output, text)


def adapt_idma_trace_path(source: Path, output: Path) -> dict:
    """Evaluate the DMA filename when the deferred tracer opens its file."""
    text = source.read_text()
    before = '''            string trace_file;
            initial begin
                // We need to schedule the assignment into a safe region, otherwise
                // `hart_id_i` won't have a value assigned at the beginning of the first
                // delta cycle.
`ifndef VERILATOR
                #0;
`endif
                $sformat(trace_file, "dma_trace_%05x_%05x.log", hart_id_i, c);
            end
            // attach the tracer
            `IDMA_TRACER_RW_AXI(gen_backend[c].i_idma_backend_rw_axi, trace_file);'''
    after = '''            // The trace macro opens its file after reset is released.
            `IDMA_TRACER_RW_AXI(gen_backend[c].i_idma_backend_rw_axi,
                $sformatf("dma_trace_%05x_%05x.log", hart_id_i, c));'''
    if text.count(before) != 1:
        raise ValueError("Unexpected iDMA trace filename initialization")
    return save_adaptation(source, output, text.replace(before, after))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gwaihir", type=Path, default=Path("/work/src/gwaihir"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--method", choices=BUILD_MODES, default="multiplane")
    parser.add_argument("--payload-bits", type=int, choices=(512, 256, 128), default=512,
                        help="Payload width; use the task instruction's fixed evaluation profile")
    parser.add_argument("--rtl-snapshot", type=Path, help="Prepared common QC RTL snapshot")
    parser.add_argument("--network-context", type=Path,
                        help="Controller-owned common generated package for both stages")
    parser.add_argument("--bender", default="/work/tools/bender")
    parser.add_argument("--verilator", default="/work/tools/verilator/bin/verilator")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--build", action="store_true", help="Build a runnable binary; otherwise lint")
    action.add_argument("--prepare-only", action="store_true",
                        help="Write adapted sources and a binary-build recipe without invoking Verilator")
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--simulation-threads", type=int, default=1,
                        help="Simulation threads; use the task instruction's fixed evaluation profile")
    parser.add_argument("--cxx-optimization", choices=("Os", "O2", "O3"), default="Os",
                        help="Compiler optimization; use the task instruction's fixed evaluation profile")
    args = parser.parse_args()
    if args.method == "candidate" and args.rtl_snapshot is None:
        parser.error("Candidate builds require --rtl-snapshot")
    preparation_start = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    if args.jobs < 1 or args.simulation_threads < 1:
        parser.error("Compiler and simulation thread counts must be positive")
    args.gwaihir = args.gwaihir.resolve()
    if args.output is None:
        args.output = Path("/work/simulation") / args.method
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = read_inputs(args.gwaihir, args.bender)
    sources = inputs["simulation"]
    snapshot_identity = None
    excluded_analog_models = []
    if args.rtl_snapshot is not None:
        args.rtl_snapshot = args.rtl_snapshot.resolve()
        snapshot_identity = verify_snapshot(args.rtl_snapshot)
        floo = Path(inputs["floo_noc"].strip())
        core_sources = inputs["core"]
        # The complete library contains a deprecated transistor-level pad
        # model. It is absent from the original system's dependency graph and
        # is outside this standard-cell router interface. Verilator rejects
        # its PMOS primitives even when the model is never instantiated.
        excluded_analog_models = [line for line in core_sources.splitlines()
                                  if line.endswith("/src/deprecated/pad_functional.sv")]
        if any(path in sources for path in excluded_analog_models):
            raise ValueError("The original system unexpectedly instantiates the analog pad model")
        core_sources = "\n".join(line for line in core_sources.splitlines()
                                 if line not in excluded_analog_models) + "\n"
        sources = retain_floo_definitions(sources, core_sources, floo)
        sources = redirect_filelist(sources, floo, args.rtl_snapshot)
    cheshire = Path(inputs["cheshire"].strip())
    original_soc = cheshire / "hw/cheshire_soc.sv"
    adapted_soc = args.output / "cheshire_soc.sv"
    compatibility = [adapt_cheshire(original_soc, adapted_soc)]
    if sources.count(str(original_soc)) != 1:
        raise ValueError("Cheshire SoC not present exactly once in the system source list")
    sources = sources.replace(str(original_soc), str(adapted_soc))
    dpi_import = ('import "DPI-C" context function byte read_section('
                  'input longint address, inout byte buffer[], input longint len);')
    bridge = '`include "elf_section_bridge.svh"'
    original_vip = cheshire / "target/sim/src/vip_cheshire_soc.sv"
    vip_text = original_vip.read_text()
    if vip_text.count(dpi_import) != 1 or sources.count(str(original_vip)) != 1:
        raise ValueError("Unexpected Cheshire ELF transport import")
    uart_conversion = "line = {>>8{uart_read_buf}};"
    if vip_text.count(uart_conversion) != 1:
        raise ValueError("Unexpected Cheshire UART byte-to-string conversion")
    # Verilator 5.052 lowers this queue streaming cast to an incompatible
    # VlQueue<string> C++ helper. Preserve the byte order in the log string.
    vip_text = vip_text.replace(uart_conversion,
        'line = "";\n'
        '          foreach (uart_read_buf[byte_index])\n'
        '            line = {line, uart_read_buf[byte_index]};')
    adapted_vip = args.output / "vip_cheshire_soc.sv"
    compatibility.append(save_adaptation(original_vip, adapted_vip, vip_text.replace(dpi_import, bridge)))
    sources = sources.replace(str(original_vip), str(adapted_vip))
    jtag_path, = re.findall(r'[^"\s]+/tb/jtag_dmi/jtag_test\.sv', sources)
    adapted_jtag = args.output / "jtag_test.sv"
    compatibility.append(adapt_jtag(Path(jtag_path), adapted_jtag))
    sources = sources.replace(jtag_path, str(adapted_jtag))
    snitch_cc_path, = re.findall(r'[^"\s]+/hw/snitch_cluster/src/snitch_cc\.sv', sources)
    adapted_snitch_cc = args.output / "snitch_cc.sv"
    compatibility.append(adapt_snitch_tracer(Path(snitch_cc_path), adapted_snitch_cc))
    sources = sources.replace(snitch_cc_path, str(adapted_snitch_cc))
    idma = Path(inputs["idma"].strip())
    compatibility.append(adapt_idma_tracer(
        idma / "target/rtl/include/idma/tracer.svh", args.output / "idma/tracer.svh",
    ))
    original_idma_top = idma / "src/frontend/inst64/idma_inst64_top.sv"
    adapted_idma_top = args.output / "idma_inst64_top.sv"
    if sources.count(str(original_idma_top)) != 1:
        raise ValueError("Expected one original iDMA instruction frontend")
    compatibility.append(adapt_idma_trace_path(original_idma_top, adapted_idma_top))
    sources = sources.replace(str(original_idma_top), str(adapted_idma_top))
    hwpe_path, = re.findall(r'[^"\s]+/rtl/hwpe_ctrl_slave\.sv', sources)
    hwpe_text = Path(hwpe_path).read_text()
    # The variable sw_evt index makes Verilator conservatively consider the
    # whole packed flags struct written by the flop. Keep the same register
    # and index semantics in a separate vector, then wire the struct field.
    marker = "  logic triggered_q;"
    if hwpe_text.count(marker) != 1 or hwpe_text.count("flags_o.sw_evt") != 4:
        raise ValueError("Unexpected HWPE software event register")
    hwpe_text = hwpe_text.replace("flags_o.sw_evt", "task_sw_evt_q")
    hwpe_text = hwpe_text.replace(marker, marker + "\n"
        "  logic [$bits(flags_o.sw_evt)-1:0] task_sw_evt_q;\n"
        "  assign flags_o.sw_evt = task_sw_evt_q;")
    adapted_hwpe = args.output / "hwpe_ctrl_slave.sv"
    compatibility.append(save_adaptation(Path(hwpe_path), adapted_hwpe, hwpe_text))
    sources = sources.replace(hwpe_path, str(adapted_hwpe))
    # The fixture passes this exact package constant to vip.DutCfg. Referencing
    # it directly avoids a hierarchical constant in the author's typedef macro.
    original_tasks = args.gwaihir / "target/sim/include/tb_gwaihir_tasks.svh"
    tasks_text = original_tasks.read_text()
    before = "`CHESHIRE_TYPEDEF_ALL(, fix.vip.DutCfg)"
    if tasks_text.count(before) != 1:
        raise ValueError("Unexpected Gwaihir testbench typedef")
    if tasks_text.count(dpi_import) != 1:
        raise ValueError("Unexpected Gwaihir ELF transport import")
    tasks_text = tasks_text.replace(
        before, "`CHESHIRE_TYPEDEF_ALL(, gwaihir_pkg::CheshireCfg)",
    ).replace(dpi_import, bridge)
    if args.payload_bits == 128:
        # One 128-bit SRAM bank per NoC word makes $clog2(NumBanksPerWord)
        # zero. Keep the author's byte/row/address mapping, expressing the
        # bank selection as a shift and mask so the zero-bit case returns 0.
        before = "addr[SramBankSelOffset   +: SramBankSelWidth    ]"
        if tasks_text.count(before) != 2:
            raise ValueError("Unexpected original SRAM bank selection")
        tasks_text = tasks_text.replace(before,
            "int'((addr >> SramBankSelOffset) & ((64'b1 << SramBankSelWidth) - 1))")
    # Generated C++ filenames contain repeated nested class-scope names. The
    # author's long generate labels exceed POSIX NAME_MAX in Verilator 5.052.
    # Shorten these private testbench scope names only; memory hierarchy,
    # preload accesses and all DUT instance names are unchanged.
    for old, new in (("gen_fastmode_class_per_l2_tile", "g_t"),
                     ("gen_fastmode_class_per_l2_col", "g_c"),
                     ("gen_fastmode_class_per_l2_row", "g_r"),
                     ("class_fastmode_l2", "l2_view")):
        tasks_text = re.sub(r"\b" + old + r"\b", new, tasks_text)
    compatibility.append(save_adaptation(original_tasks, args.output / "tb_gwaihir_tasks.svh", tasks_text))
    # FlooGen embeds channel counts as literals in the type macros. Regenerate
    # from the author YAML so selecting VC also selects one physical channel.
    implementation = select_config(args.method, None if args.rtl_snapshot is None else
                                   args.rtl_snapshot / "hw/synth/floo_synth_params_pkg.sv")
    package_path, = re.findall(r'[^"\s]+/floo_gwaihir_noc_pkg\.sv', sources)
    adapted_package = args.output / "floo_gwaihir_noc_pkg.sv"
    rtl_sha256 = None if snapshot_identity is None else snapshot_identity["rtl_sha256"]
    context_root = args.network_context or args.output / "network_context"
    if args.network_context is None:
        create_context(args.gwaihir, context_root, implementation=implementation,
                       payload_bits=args.payload_bits, rtl_sha256=rtl_sha256,
                       original_package=Path(package_path))
    network_context, method_config = install_context(
        context_root, args.output, implementation=implementation,
        payload_bits=args.payload_bits, rtl_sha256=rtl_sha256,
    )
    sources = sources.replace(package_path, str(adapted_package))
    cluster_source = args.gwaihir / "hw/cluster_tile.sv"
    if args.method == "candidate":
        for name in ("cluster_tile.sv", "cheshire_tile.sv", "mem_tile.sv",
                     "spm_tile.sv", "dummy_tile.sv"):
            original = args.gwaihir / "hw" / name
            if sources.count(str(original)) != 1:
                raise ValueError(f"Expected one original system tile: {name}")
            target = args.output / name
            text = configure_system_router(original.read_text(), implementation)
            compatibility.append(save_adaptation(original, target, text))
            sources = sources.replace(str(original), str(target))
        cluster_source = args.output / "cluster_tile.sv"
    cluster_config = None
    if args.payload_bits != 512:
        cluster_config = adapt_cluster_width(args.gwaihir, args.output, cluster_source,
                                            payload_bits=args.payload_bits)
        original = str(cluster_source)
        if sources.count(original) != 1:
            raise ValueError("Expected one original cluster_tile source")
        sources = sources.replace(original, str(args.output / "cluster_tile.sv"))
    filelist = args.output / "sources.f"
    filelist.write_text(sources)
    binary_recipe = args.build or args.prepare_only
    command = [
        args.verilator, *(["--cc", "--main", "--exe"] if binary_recipe else ["--lint-only"]),
        "--timing", "--assert",
        # Author code passes packed protocol fields to enum ports. Match the
        # commercial frontend's bit-preserving implicit enum conversion.
        "-Wno-fatal", "-Wno-ENUMVALUE", "--timescale", "1ns/1ps", "--top-module", "tb_gwaihir_top",
        "-I" + str(args.output),
        "-I" + str(Path(__file__).resolve().parent.parent / "simulation"),
        "--Mdir", str(args.output / "obj_dir"), "-f", str(filelist),
    ]
    if args.simulation_threads != 1:
        # This changes only the pinned simulator's scheduling. Keep all DPI
        # calls serialized; the original ELF loader uses shared parser state.
        command += ["--threads", str(args.simulation_threads),
                    "--hierarchical-threads", str(args.simulation_threads),
                    "--threads-dpi", "none"]
    build_command = None
    if binary_recipe:
        # Compile the original repeated cluster tile once. This is a compiler
        # boundary, with the same RTL, clocks, interfaces, and testbench.
        control = args.output / "clusters.vlt"
        control.write_text('`verilator_config\nhier_block -module "cluster_tile"\n')
        # Keep code generation separate: nested --binary builds hold Make
        # jobserver slots and serialized the parent compilation in the pilot.
        command += ["--hierarchical", "--output-groups", "0", str(control),
                    str(cheshire / "target/sim/src/elfloader.cpp"),
                    str(Path(__file__).resolve().parent.parent / "simulation/elf_section_bridge.cpp")]
        build_command = ["make", "-C", str(args.output / "obj_dir"),
                         "-f", "Vtb_gwaihir_top_hier.mk", f"-j{args.jobs}",
                         f"OPT_FAST=-{args.cxx_optimization}", "hier_build"]
    identity = {
        "state": "prepared" if args.prepare_only else ("building" if args.build else "linting"),
        "started_utc": started_utc,
        "targets": TARGETS, "command": command,
        "build_command": build_command,
        "excluded_uninstantiated_processors": ["cv32e40p", "ibex"],
        "method": args.method, "method_config": method_config,
        "network_context": network_context,
        "implementation_config": asdict(implementation),
        "payload_bits": args.payload_bits, "scaling_pilot": args.payload_bits != 512,
        "cluster_config": cluster_config,
        "cxx_optimization": args.cxx_optimization,
        "simulation_threads": args.simulation_threads,
        "compatibility": compatibility,
        "source_list_sha256": hashlib.sha256(sources.encode()).hexdigest(),
        "rtl_snapshot": snapshot_identity,
        "excluded_uninstantiated_analog_models": excluded_analog_models,
        "release_validated": False,
        "preparation_wall_time_s": time.monotonic() - preparation_start,
    }
    identity_path = args.output / "compile_identity.json"
    identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps(identity), flush=True)
    if args.prepare_only:
        return
    start = time.monotonic()
    result = subprocess.run(command, cwd=args.gwaihir)
    if result.returncode == 0 and build_command:
        result = subprocess.run(build_command, cwd=args.gwaihir)
    identity.update(exit_code=result.returncode, wall_time_s=time.monotonic() - start,
                    total_wall_time_s=time.monotonic() - preparation_start,
                    state="complete" if result.returncode == 0 else "failed")
    if result.returncode == 0 and args.build:
        # Bind later original-test receipts to this independently rebuilt
        # executable, rather than accepting the runner's hash as its own anchor.
        binary = args.output / "obj_dir/Vtb_gwaihir_top"
        digest = hashlib.sha256()
        with binary.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        identity["simulator_sha256"] = digest.hexdigest()
    identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps(identity), flush=True)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
