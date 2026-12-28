#!/usr/bin/env python3
"""CLI entrypoint reading config.yaml and delegating to build_candidate.py / evaluate.py."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise TypeError("config.yaml must contain a YAML mapping")
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "evaluate"))
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args, extra = parser.parse_known_args(argv)
    cfg = load_config(args.config)
    res = lambda v: str(Path(v) if Path(v).is_absolute() else APP_DIR / v)
    if args.action == "build":
        script, defaults = "build_candidate.py", [
            ("--source", res(cfg["source_dir"])),
            ("--output", res(cfg["output_binary"])),
        ]
    else:
        script, defaults = "evaluate.py", [
            ("--suite", res(cfg["public_suite"])),
            ("--binary", res(cfg["output_binary"])),
            ("--target", str(cfg["target"])),
        ]
    cmd = [sys.executable, str(APP_DIR / script)]
    for flag, val in defaults:
        if not any(a == flag or a.startswith(flag + "=") for a in extra):
            cmd.extend((flag, val))
    subprocess.run([*cmd, *extra], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
