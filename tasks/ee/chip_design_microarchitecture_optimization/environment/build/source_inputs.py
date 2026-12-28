"""Capture Bender's fixed dependency lists before installing read-only inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


TARGETS = (
    "rtl", "cva6", "cv64a6_imafdchsclic_sv39_wb", "snitch_cluster",
    "gw_gen_rtl", "simulation", "test", "idma_test",
)
QUERIES = {
    "simulation": ["script", "verilator", "--top", "tb_gwaihir_top", "-e", "cv32e40p",
                   "-e", "ibex", "--keep-excluded-incdirs",
                   *(flag for target in TARGETS for flag in ("-t", target))],
    "core": ["script", "flist-plus", "-p", "floo_noc", "-t", "rtl"],
    "physical": ["script", "flist-plus", "-p", "floo_noc", "-t", "rtl", "-t", "floo_synth"],
    **{name: ["path", name] for name in ("floo_noc", "cheshire", "idma")},
}
MANIFEST = "task_bender_inputs.json"


def identity(root: Path, bender: Path) -> dict:
    return {
        "format": 1, "gwaihir": str(root.resolve()),
        "bender_sha256": hashlib.sha256(bender.read_bytes()).hexdigest(),
        "lock_sha256": hashlib.sha256((root / "Bender.lock").read_bytes()).hexdigest(),
        "queries": QUERIES,
    }


def collect(root: Path, bender: Path) -> dict:
    before = identity(root, bender)
    command = [str(bender), "-d", str(root.resolve()), "--local", "--git-submodules", "false",
               "--suppress", "W22"]
    outputs = {name: subprocess.check_output([*command, *arguments], text=True)
               for name, arguments in QUERIES.items()}
    if identity(root, bender) != before:
        raise ValueError("Bender input identity changed during collection")
    return {**before, "outputs": outputs}


def read_inputs(root: Path, bender: str | Path) -> dict[str, str]:
    root, bender = root.resolve(), Path(bender).resolve(strict=True)
    path = root / MANIFEST
    if not path.exists():
        # QC source trees can still generate these inputs directly. Released
        # read-only installations always contain the build-time manifest.
        return collect(root, bender)["outputs"]
    record = json.loads(path.read_text())
    expected = identity(root, bender)
    if {key: record.get(key) for key in expected} != expected:
        raise ValueError("Installed Bender inputs differ from their fixed context")
    outputs = record["outputs"]
    if set(outputs) != set(QUERIES) or any(not isinstance(value, str) for value in outputs.values()):
        raise ValueError("Incomplete installed Bender outputs")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gwaihir", type=Path, default=Path("/work/src/gwaihir"))
    parser.add_argument("--bender", type=Path, default=Path("/work/tools/bender"))
    args = parser.parse_args()
    destination = args.gwaihir / MANIFEST
    record = collect(args.gwaihir, args.bender)
    with destination.open("x") as output:
        output.write(json.dumps(record, indent=2) + "\n")
    destination.chmod(0o444)
    print(json.dumps({"manifest": str(destination), "queries": len(QUERIES),
                      "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
