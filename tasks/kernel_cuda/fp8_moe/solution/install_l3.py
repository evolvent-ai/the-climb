#!/usr/bin/env python3
"""Install the trusted packed L3 artifact into the editable task workspace."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


def toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: install_l3.py PACKED_SOLUTION APP_DIR")
    packed_path = Path(sys.argv[1]).resolve()
    app_dir = Path(sys.argv[2]).resolve()
    packed = json.loads(packed_path.read_text(encoding="utf-8"))
    spec = packed["spec"]
    source_dir = app_dir / "solution" / "oracle_l3"
    if source_dir.exists() or source_dir.is_symlink():
        shutil.rmtree(source_dir) if source_dir.is_dir() and not source_dir.is_symlink() else source_dir.unlink()
    source_dir.mkdir(parents=True)

    seen: set[str] = set()
    for source in packed["sources"]:
        relative = Path(source["path"])
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError(f"unsafe source path: {source['path']!r}")
        key = relative.as_posix()
        if key in seen:
            raise ValueError(f"duplicate source path: {key}")
        seen.add(key)
        destination = (source_dir / relative).resolve()
        destination.relative_to(source_dir.resolve())
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(source["content"], encoding="utf-8")

    lines = [
        "[solution]",
        f"name = {toml_string(str(packed['name']))}",
        f"definition = {toml_string(str(packed['definition']))}",
        f"author = {toml_string(str(packed['author']))}",
        "",
        "[build]",
        f"language = {toml_string(str(spec['language']))}",
        'source_dir = "oracle_l3"',
        f"entry_point = {toml_string(str(spec['entry_point']))}",
        "destination_passing_style = " + ("true" if spec.get("destination_passing_style") else "false"),
    ]
    if spec.get("binding") is not None:
        lines.append(f"binding = {toml_string(str(spec['binding']))}")
    (app_dir / "config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (app_dir / "solution.json").write_text(
        json.dumps(packed, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
