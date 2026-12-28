"""Generate once and bind the network package shared by both evaluation stages.

The package comes from the locked author YAML and FlooGen. Only the captured
four implementation choices and the operator's fixed instance width vary.
This content binding complements the separate elaborated router comparison.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from implementation_config import BUILD_MODES, VC_NAMES, ImplementationConfig, select_config
from rtl_snapshot import verify_snapshot
from source_inputs import read_inputs


PACKAGE = "floo_gwaihir_noc_pkg.sv"
CONFIG = "gwaihir_noc.yml"
CONTRACT = "gwaihir_memory_router_v1"
FIELDS = {"format", "physical_contract", "rtl_sha256", "payload_bits",
          "implementation_config", "package_sha256", "config_sha256",
          "original_package_sha256", "original_config_sha256"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_descriptor(value: dict) -> dict:
    if (not isinstance(value, dict) or set(value) != FIELDS
            or type(value["format"]) is not int or value["format"] != 1
            or value["physical_contract"] != CONTRACT
            or type(value["payload_bits"]) is not int or value["payload_bits"] not in (128, 256, 512)):
        raise ValueError("Invalid shared network descriptor")
    for field in FIELDS:
        if not field.endswith("_sha256"):
            continue
        item = value[field]
        if field == "rtl_sha256" and item is None:
            # Standalone author preparation has no captured candidate. The
            # evaluator additionally requires its exact captured RTL digest.
            continue
        if not isinstance(item, str) or re.fullmatch(r"[0-9a-f]{64}", item) is None:
            raise ValueError(f"Invalid shared network digest: {field}")
    try:
        selected = ImplementationConfig(**value["implementation_config"])
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid shared implementation configuration") from error
    if asdict(selected) != value["implementation_config"]:
        raise ValueError("Shared implementation configuration is not canonical")
    return value


def verify_package(path: Path, descriptor: dict) -> dict:
    validate_descriptor(descriptor)
    if not path.is_file() or path.is_symlink() or digest(path) != descriptor["package_sha256"]:
        raise ValueError("Generated network package differs from the shared context")
    return descriptor


def verify_context(root: Path) -> dict:
    manifest = root / "context.json"
    if root.is_symlink() or manifest.is_symlink():
        raise ValueError("Shared network context must be regular captured files")
    record = json.loads(manifest.read_text())
    if set(record) != {"descriptor", "provenance"}:
        raise ValueError("Invalid shared network context manifest")
    descriptor = verify_package(root / PACKAGE, record["descriptor"])
    config = root / CONFIG
    if not config.is_file() or config.is_symlink() or digest(config) != descriptor["config_sha256"]:
        raise ValueError("Generated network configuration differs from the shared context")
    return descriptor


def create_context(gwaihir: Path, output: Path, *, implementation: ImplementationConfig,
                   payload_bits: int, rtl_sha256: str | None, original_package: Path) -> dict:
    if type(payload_bits) is not int or payload_bits not in (128, 256, 512):
        raise ValueError("The fixed network width must be 128, 256 or 512 bits")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    original_config = gwaihir / "cfg" / CONFIG
    before = {"original_config_sha256": digest(original_config),
              "original_package_sha256": digest(original_package)}
    text = original_config.read_text()
    if text.count("    data_width: 512") != 2:
        raise ValueError("Unexpected original Gwaihir wide-channel configuration")
    text = text.replace("    data_width: 512", f"    data_width: {payload_bits}")
    for old, new in (("  decouple_rw: Phys", f"  decouple_rw: {implementation.wide_rw_decouple}"),
                     ("  vc_impl: naive", f"  vc_impl: {VC_NAMES[implementation.vc_impl]}")):
        if text.count(old) != 1:
            raise ValueError("Unexpected original Gwaihir routing configuration")
        text = text.replace(old, new)
    # Disable unused FP wide-reduction offload while preserving narrow/wide multicast and barrier.
    text, removed = re.subn(
        r"    en_wide_reduction:[^\n]*\n(?:      [^\n]*\n)+",
        "",
        text,
    )
    if removed != 1:
        raise ValueError("Unexpected original Gwaihir collective reduction configuration")
    config = output / CONFIG
    config.write_text(text)
    command = [str(gwaihir / ".venv/bin/floogen"), "pkg", "-c", str(config),
               "-o", str(output), "--no-format"]
    subprocess.run(command, cwd=gwaihir, check=True)
    package = output / PACKAGE
    pkg_text = package.read_text()
    if "floo_wide_red_data_t" not in pkg_text and "endpackage" in pkg_text:
        red_typedefs = (
            "\n  typedef logic [AxiCfgW.DataWidth-1:0] floo_wide_red_data_t;\n"
            "`FLOO_RED_TYPEDEF_REQ_RSP_LINK(wide, floo_wide_red_data_t, wide_req, wide_rsp)\n\n"
            "endpackage"
        )
        package.write_text(pkg_text.replace("endpackage", red_typedefs, 1))
    expected = ("`FLOO_TYPEDEF_NW_LINK_ALL(req, rsp, wide, req, rsp, wide)"
                if implementation.wide_rw_decouple == "None" else
                "`FLOO_TYPEDEF_NW_VIRT_CHAN_LINK_ALL(req, rsp, wide, req, rsp, wide, "
                f"{implementation.virtual_channels}, {implementation.physical_channels})")
    if package.read_text().count(expected) != 1:
        raise ValueError("FlooGen emitted an unexpected wide-link type")
    if (before["original_config_sha256"] != digest(original_config)
            or before["original_package_sha256"] != digest(original_package)):
        raise ValueError("Author network inputs changed during generation")
    descriptor = validate_descriptor({
        "format": 1, "physical_contract": CONTRACT, "rtl_sha256": rtl_sha256,
        "payload_bits": payload_bits, "implementation_config": asdict(implementation),
        "package_sha256": digest(package), "config_sha256": digest(config), **before,
    })
    record = {"descriptor": descriptor, "provenance": {
        "generator_command": command, "original_package": str(original_package),
        "original_config": str(original_config),
    }}
    (output / "context.json").write_text(json.dumps(record, indent=2) + "\n")
    for path in output.iterdir():
        if path.is_file():
            path.chmod(0o444)
    output.chmod(0o555)
    return verify_context(output)


def install_context(root: Path, output: Path, *, implementation: ImplementationConfig,
                    payload_bits: int, rtl_sha256: str | None) -> tuple[dict, dict]:
    descriptor = verify_context(root)
    if (descriptor["implementation_config"] != asdict(implementation)
            or descriptor["payload_bits"] != payload_bits or descriptor["rtl_sha256"] != rtl_sha256):
        raise ValueError("Shared network context belongs to a different RTL/configuration")
    package = output / PACKAGE
    config = output / CONFIG
    shutil.copyfile(root / PACKAGE, package)
    shutil.copyfile(root / CONFIG, config)
    verify_package(package, descriptor)
    if digest(config) != descriptor["config_sha256"] or verify_context(root) != descriptor:
        raise ValueError("Shared network context changed during installation")
    provenance = json.loads((root / "context.json").read_text())["provenance"]
    identity = {
        "source": provenance["original_package"], "adapted": str(package),
        "original_sha256": descriptor["original_package_sha256"],
        "adapted_sha256": descriptor["package_sha256"],
        "config": {"source": provenance["original_config"], "adapted": str(config),
                   "original_sha256": descriptor["original_config_sha256"],
                   "adapted_sha256": descriptor["config_sha256"]},
        "generator_command": provenance["generator_command"],
        "wide_virtual_channels": implementation.virtual_channels,
        "wide_physical_channels": implementation.physical_channels, "payload_bits": payload_bits,
    }
    return descriptor, identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gwaihir", type=Path, default=Path("/work/src/gwaihir"))
    parser.add_argument("--bender", default="/work/tools/bender")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=BUILD_MODES, required=True)
    parser.add_argument("--rtl-snapshot", type=Path)
    parser.add_argument("--payload-bits", type=int, choices=(128, 256, 512), required=True)
    args = parser.parse_args()
    captured = verify_snapshot(args.rtl_snapshot) if args.rtl_snapshot is not None else None
    config = select_config(args.method, None if captured is None else
                           args.rtl_snapshot / "hw/synth/floo_synth_params_pkg.sv")
    inputs = read_inputs(args.gwaihir, args.bender)
    original, = re.findall(r'[^"\s]+/floo_gwaihir_noc_pkg\.sv', inputs["simulation"])
    result = create_context(args.gwaihir, args.output, implementation=config,
                            payload_bits=args.payload_bits,
                            rtl_sha256=None if captured is None else captured["rtl_sha256"],
                            original_package=Path(original))
    if captured is not None and verify_snapshot(args.rtl_snapshot) != captured:
        raise ValueError("Captured RTL changed during network generation")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
