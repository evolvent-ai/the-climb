"""Build the original offload and six TREE broadcast programs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


SIZES = (1024, 2048, 4096, 8192, 16384, 32768)
LLVM = Path("/opt/task-noc-snitch-llvm")
GCC = Path("/opt/task-noc-gcc/bin")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gwaihir", type=Path, default=Path("/work/src/gwaihir"))
    parser.add_argument("--bender", type=Path, default=Path("/work/tools/bender"))
    parser.add_argument("--output", type=Path, default=Path("/work/software"))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=list(SIZES))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("The build job count must be positive")
    root = args.gwaihir.resolve()
    bender = args.bender.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, BENDER_GIT_SUBMODULES="false", BENDER_LOCAL="true",
               SN_LLVM_BINROOT=str(LLVM / "bin"))
    env["PATH"] = f"{root}/.venv/bin:{bender.parent}:{env['PATH']}"
    gcc = GCC / "riscv-none-elf-gcc"
    lto_plugin = subprocess.check_output([str(gcc), "-print-file-name=liblto_plugin.so"], text=True).strip()
    if not Path(lto_plugin).is_file():
        lto_plugin = str(GCC.parent / "lib/bfd-plugins/liblto_plugin.so")
    if not Path(lto_plugin).is_file():
        raise FileNotFoundError("The locked GCC LTO plugin is missing")
    common = [
        "make", f"-j{args.jobs}", f"GW_ROOT={root}", f"BENDER={bender}", "_GW_NO_DEPS_GOALS=%",
        f"CHS_SW_CC={gcc}", f"CHS_SW_AR={GCC}/riscv-none-elf-ar",
        f"CHS_SW_OBJCOPY={GCC}/riscv-none-elf-objcopy",
        f"CHS_SW_OBJDUMP={GCC}/riscv-none-elf-objdump", f"CHS_SW_LTOPLUG={lto_plugin}",
        f"SN_RISCV_CC={LLVM}/bin/clang --gcc-toolchain={LLVM} --sysroot={LLVM}/riscv32-unknown-elf",
        f"SN_RISCV_CXX={LLVM}/bin/clang++ --gcc-toolchain={LLVM} --sysroot={LLVM}/riscv32-unknown-elf",
    ]
    started = time.monotonic()
    cheshire = root / "sw/cheshire/tests/simple_offload.spm.elf"
    subprocess.run([*common, str(cheshire)], cwd=root, env=env, check=True)
    programs = {"cheshire": {"path": str(cheshire), "sha256": hashlib.sha256(cheshire.read_bytes()).hexdigest()}}
    for size in args.sizes:
        build = args.output / str(size)
        flags = f"-DIMPL=TREE -DLOG2_N_ROWS=2 -DSIZE={size}"
        # These are environment values in the author's callback. Passing them
        # as Make command-line variables would suppress its appended includes
        # and architecture flags.
        env.update(SN_TESTS_RISCV_CFLAGS=flags, multicast_benchmark_RISCV_CFLAGS=flags)
        command = [*common, "multicast_benchmark", f"multicast_benchmark_BUILD_DIR={build}",
                   f"SN_TESTS_BUILDDIR={build}", "DEBUG=ON"]
        print(json.dumps({"size": size, "command": command}), flush=True)
        subprocess.run(command, cwd=root, env=env, check=True)
        elf = build / "multicast_benchmark.elf"
        programs[str(size)] = {"path": str(elf), "sha256": hashlib.sha256(elf.read_bytes()).hexdigest()}
    result = {"programs": programs, "sizes": args.sizes, "wall_time_s": time.monotonic() - started,
              "simulation_validated": False}
    (args.output / "software_identity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
