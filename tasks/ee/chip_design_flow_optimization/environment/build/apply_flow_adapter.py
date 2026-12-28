#!/usr/bin/env python3
"""Apply fixed reporting/constraint adapters with exact upstream-byte checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


RELATIVE_PATH = "flow/scripts/final_report.tcl"
UPSTREAM_SHA256 = "431bbf48065fa534369e78fb846390e8b32226800311c2c927afe27e63f8e7b2"
SDC_RELATIVE_PATH = "flow/designs/sky130hd/ibex/constraint.sdc"
SDC_UPSTREAM_SHA256 = "b1dd842bea84e17f95acc15b853bff822f4197849f1fbbfb10c7f7ce625e3547"
SDC_FIXED_SHA256 = "5db11661ad4b82584c55578980a3c24e1ebd2c1d7cfa3bbed1298a14bef5feba"
OPTIONAL_IMAGES = b'''# Save a final image if openroad is compiled with the gui
if {[expr [llength [info procs save_image]] > 0]} {
    gui::show "source $::env(SCRIPTS_DIR)/save_images.tcl" false
}
'''


def apply(root: Path) -> dict[str, str]:
    target = root / RELATIVE_PATH
    original = target.read_bytes()
    old_sha = hashlib.sha256(original).hexdigest()
    if old_sha != UPSTREAM_SHA256 or original.count(OPTIONAL_IMAGES) != 1:
        raise ValueError("unexpected pinned final_report.tcl; refusing the headless adapter")
    revised = original.replace(OPTIONAL_IMAGES, b"")
    target.write_bytes(revised)
    return {
        "adapter": "headless_final_report_v1",
        "path": RELATIVE_PATH,
        "upstream_sha256": old_sha,
        "adapted_sha256": hashlib.sha256(revised).hexdigest(),
        "scope": "remove optional final GUI image export only; retain RCX, STA and all physical outputs",
    }


def write_fixed_sdc(root: Path, destination: Path) -> dict[str, object]:
    """Preserve the vendor SDC and expose the task's fixed 15 ns constraint."""
    original = (root / SDC_RELATIVE_PATH).read_bytes()
    if hashlib.sha256(original).hexdigest() != SDC_UPSTREAM_SHA256:
        raise ValueError("unexpected pinned Ibex constraint; refusing the fixed-clock adapter")
    revised = original.replace(b"set clk_period 10.0\n", b"set clk_period 15.0\n")
    if hashlib.sha256(revised).hexdigest() != SDC_FIXED_SHA256:
        raise ValueError("fixed-clock adapter did not produce the exact frozen constraint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        output.write(revised)
    return {
        "adapter": "ibex_sky130hd_fixed_clock_15ns_v1",
        "path": str(destination), "upstream_path": SDC_RELATIVE_PATH,
        "upstream_sha256": SDC_UPSTREAM_SHA256, "sha256": SDC_FIXED_SHA256,
        "clock_period_ns": 15.0, "io_delay_fraction": 0.2,
        "scope": "fixed task constraint; vendor SDC preserved; only clock literal 10.0 to 15.0",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orfs-root", type=Path, action="append", required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--fixed-sdc", type=Path)
    args = parser.parse_args()
    records = [apply(root) for root in args.orfs_root]
    if any(record != records[0] for record in records):
        raise ValueError("protected and editable adapter views differ")
    record = records[0]
    constraint = write_fixed_sdc(args.orfs_root[0], args.fixed_sdc) if args.fixed_sdc else None
    if args.manifest is not None:
        manifest = json.loads(args.manifest.read_text())
        manifest["orfs"]["flow_adapters"] = [record]
        if constraint is not None:
            manifest["design"]["fixed_sdc"] = constraint
            manifest["design"]["clock_period_ns"] = 15.0
        args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if args.receipt is not None:
        args.receipt.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, sort_keys=True))
    if constraint is not None:
        print(json.dumps(constraint, sort_keys=True))


if __name__ == "__main__":
    main()
