"""Bootstrap pinned upstream sources and tools for the NoC migration pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import urllib.request
import zipfile


ROOT = Path("/work")
BENDER_SHA256 = "59a36723b056a06b266dc68d4ceedcd0aa17a1c096e8c2ea512af264ff6a13f6"
VERILATOR_COMMIT = "ea338be98e1e838d3518809ce8899f85a009963c"
GWAIHIR_COMMIT = "fb9ade4e1844a883985753640ed0c00bc52702c1"


def run(argv: list[str], *, cwd: Path | None = None, env: dict | None = None) -> str:
    cwd = ROOT if cwd is None else cwd
    print(json.dumps({"command": argv, "cwd": str(cwd)}), flush=True)
    started = time.monotonic()
    result = subprocess.run(argv, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    print(result.stdout, end="", flush=True)
    print(json.dumps({"exit_code": result.returncode, "seconds": time.monotonic() - started}), flush=True)
    result.check_returncode()
    return result.stdout.strip()


def checkout(name: str, repository: str, commit: str) -> Path:
    destination = ROOT / "src" / name
    if not (destination / ".git").exists():
        destination.mkdir(parents=True, exist_ok=True)
        run(["git", "init", str(destination)])
        run(["git", "remote", "add", "origin", repository], cwd=destination)
        run(["git", "fetch", "--depth", "1", "origin", commit], cwd=destination)
        run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=destination)
    actual = run(["git", "rev-parse", "HEAD"], cwd=destination)
    if actual != commit:
        raise ValueError(f"Unexpected revision in {destination}: {actual}")
    return destination


def inspect_tools() -> None:
    commands = {
        "openroad": ["/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad", "-version"],
        "yosys": ["/OpenROAD-flow-scripts/tools/install/yosys/bin/yosys", "-V"],
        "klayout": ["klayout", "-v"],
        "python": ["python3", "--version"],
        "compiler": ["g++", "--version"],
        "cpu": ["lscpu"],
    }
    identity = {name: run(command) for name, command in commands.items()}
    identity["binaries"] = {
        name: {"path": argv[0], "sha256": hashlib.sha256(Path(argv[0]).read_bytes()).hexdigest()}
        for name, argv in commands.items() if name in ("openroad", "yosys")
    }
    identity["embedded_revisions_verified"] = (
        "91e5f5ff2" in identity["openroad"] and "a5af9d690" in identity["yosys"]
    )
    (ROOT / "tool_identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    if not identity["embedded_revisions_verified"]:
        print("Embedded tool revisions unavailable; use upstream build provenance and file hashes. "
              "Exact submodule provenance remains a release check.", flush=True)


def fetch_sources() -> None:
    tools = ROOT / "tools"
    tools.mkdir(exist_ok=True)
    bender = tools / "bender"
    if not bender.exists():
        archive = tools / "bender-0.32.1.tar.xz"
        urllib.request.urlretrieve(
            "https://github.com/pulp-platform/bender/releases/download/v0.32.1/"
            "bender-x86_64-unknown-linux-gnu.tar.xz", archive,
        )
        if hashlib.sha256(archive.read_bytes()).hexdigest() != BENDER_SHA256:
            raise ValueError("Bender download checksum mismatch")
        with tarfile.open(archive) as package:
            members = [m for m in package if m.isfile() and Path(m.name).name == "bender"]
            if len(members) != 1:
                raise ValueError("Unexpected Bender archive")
            with package.extractfile(members[0]) as source, bender.open("wb") as target:
                shutil.copyfileobj(source, target)
        bender.chmod(0o755)
    run([str(bender), "--version"])
    gwaihir = checkout("gwaihir", "https://github.com/pulp-platform/gwaihir.git", GWAIHIR_COMMIT)
    lock_before = (gwaihir / "Bender.lock").read_bytes()
    env = dict(os.environ, BENDER_NO_PROGRESS="true", GIT_CONFIG_COUNT="1",
               GIT_CONFIG_KEY_0="url.https://github.com/.insteadOf",
               GIT_CONFIG_VALUE_0="git@github.com:")
    try:
        run([str(bender), "--git-submodules", "false", "checkout"], cwd=gwaihir, env=env)
    except subprocess.CalledProcessError as exc:
        if "core/cache_subsystem/hpdcache/rtl/include doesn't exist" not in exc.output:
            raise
        cva6, = (path for path in (gwaihir / ".bender/git/checkouts").glob("cva6-*")
                 if path.is_dir() and (path / '.git').exists())
        run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1", "--",
             "core/cache_subsystem/hpdcache", "core/cvfpu"], cwd=cva6, env=env)
        run([str(bender), "--git-submodules", "false", "checkout"], cwd=gwaihir, env=env)
    if (gwaihir / "Bender.lock").read_bytes() != lock_before:
        raise ValueError("Bender changed the author dependency lock")
    for package in ("floo_noc", "snitch_cluster", "cheshire", "common_cells", "axi"):
        location = run([str(bender), "--git-submodules", "false", "--suppress", "W22", "path", package],
                       cwd=gwaihir, env=env).splitlines()[-1]
        if package == "snitch_cluster":
            run(["git", "submodule", "update", "--init", "--force", "--recursive", "--depth", "1", "--",
                 "sw/deps/printf", "sw/deps/riscv-opcodes", "sw/deps/riscv-tests"],
                cwd=Path(location), env=env)
            if not (Path(location) / "sw/deps/printf/printf.h").is_file():
                raise FileNotFoundError("Snitch printf worktree was not materialized")
        elif package == "cheshire":
            run(["git", "submodule", "update", "--init", "--depth", "1", "--", "sw/deps/printf"],
                cwd=Path(location), env=env)
    (ROOT / "bender_lock.sha256").write_text(hashlib.sha256(lock_before).hexdigest() + "\n")


def build_verilator() -> None:
    source = checkout("verilator", "https://github.com/verilator/verilator.git", VERILATOR_COMMIT)
    target = ROOT / "tools" / "verilator"
    if not (target / "bin/verilator").exists():
        run(["autoconf"], cwd=source)
        run(["./configure", f"--prefix={target}"], cwd=source)
        run(["make", "-j", "6"], cwd=source)
        run(["make", "install"], cwd=source)
    run([str(target / "bin/verilator"), "--version"])


def generate() -> None:
    uv_env = ROOT / "tools" / "uv-env"
    if not (uv_env / "bin/uv").exists():
        run(["python3", "-m", "venv", str(uv_env)])
        run([str(uv_env / "bin/pip"), "install", "uv==0.9.24"])
    gwaihir = ROOT / "src/gwaihir"
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR="/opt/task-noc-python", UV_LINK_MODE="copy",
               BENDER_GIT_SUBMODULES="false", BENDER_NO_PROGRESS="true")
    # Image builders may inject a package mirror. The author lock names PyPI
    # and its explicitly selected PyTorch index; preserve those identities.
    for name in ("UV_INDEX", "UV_INDEX_URL", "UV_DEFAULT_INDEX", "UV_EXTRA_INDEX_URL"):
        env.pop(name, None)
    lock = json.loads((Path(__file__).resolve().parent.parent / "source_lock.json").read_text())
    run([str(uv_env / "bin/uv"), "sync", "--locked", "--no-dev", "--python", lock["python_version"],
         "--default-index", "https://pypi.org/simple"],
        cwd=gwaihir, env=env)
    env["PATH"] = f"{gwaihir}/.venv/bin:{ROOT}/tools:{env['PATH']}"
    # The upstream all target also emits commercial-simulator scripts, whose
    # prerequisites omit the model downloads. Build hardware independently;
    # the Verilator entrypoint creates its own source list after models exist.
    run(["make", "all", f"GW_ROOT={gwaihir.resolve()}", "CHS_SIM_ALL=",
         "CHS_SW_LTOPLUG=", "-j", "8"], cwd=gwaihir, env=env)


def software_tools() -> None:
    lock = json.loads((Path(__file__).resolve().parent.parent / "source_lock.json").read_text())
    for asset in lock["software_tools"].values():
        archive = ROOT / "tools" / asset["url"].rsplit("/", 1)[1]
        target = Path(asset["install_dir"])
        if not archive.exists():
            urllib.request.urlretrieve(asset["url"], archive)
        digest = hashlib.sha256()
        with archive.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != asset["sha256"]:
            raise ValueError(f"Software archive checksum mismatch: {archive}")
        target.mkdir(parents=True, exist_ok=True)
        # Install on the worker filesystem: Modal Volumes do not support the
        # hard links used by the upstream toolchain archives.
        run(["tar", "-xzf", str(archive), "--strip-components=1", "-C", str(target)])
    run(["/opt/task-noc-snitch-llvm/bin/clang", "--version"])
    run(["/opt/task-noc-gcc/bin/riscv-none-elf-gcc", "--version"])


def simulation_models() -> None:
    lock = json.loads((Path(__file__).resolve().parent.parent / "source_lock.json").read_text())
    gwaihir = ROOT / "src/gwaihir"
    bender = ROOT / "tools/bender"
    cheshire = Path(subprocess.check_output(
        [str(bender), "-d", str(gwaihir), "--git-submodules", "false", "--suppress", "W22",
         "path", "cheshire"], text=True,
    ).strip())
    destination = cheshire / "target/sim/models"
    destination.mkdir(parents=True, exist_ok=True)
    for name, asset in lock["simulation_models"].items():
        target = destination / name
        if not target.exists():
            bundled = Path(__file__).resolve().parent.parent / 'vendor' / name
            if bundled.is_file():
                if hashlib.sha256(bundled.read_bytes()).hexdigest() != asset['sha256']:
                    raise ValueError(f'Bundled simulation model checksum mismatch: {name}')
                shutil.copyfile(bundled, target)
        if not target.exists():
            archive = ROOT / "tools" / asset["url"].rsplit("/", 1)[1]
            urllib.request.urlretrieve(asset["url"], archive)
            if archive.suffix == ".zip":
                with zipfile.ZipFile(archive) as package:
                    member, = [m for m in package.namelist() if Path(m).name == name]
                    target.write_bytes(package.read(member))
            else:
                shutil.copyfile(archive, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != asset["sha256"]:
            raise ValueError(f"Simulation model checksum mismatch: {name}")
        print(json.dumps({"model": str(target), "sha256": asset["sha256"]}), flush=True)


def main() -> None:
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "sources", "verilator", "generate",
                                         "software-tools", "simulation-models"))
    parser.add_argument('--root', type=Path, default=ROOT,
                        help='Stable installation prefix; source generation uses its resolved path')
    args = parser.parse_args()
    ROOT = args.root.resolve()
    ROOT.mkdir(parents=True, exist_ok=True)
    {"inspect": inspect_tools, "sources": fetch_sources,
     "verilator": build_verilator, "generate": generate, "software-tools": software_tools,
     "simulation-models": simulation_models}[args.stage]()


if __name__ == "__main__":
    main()
