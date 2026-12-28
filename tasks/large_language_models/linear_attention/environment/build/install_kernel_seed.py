"""Install the exact manifest-listed library cache from its pinned archive."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def install(archive: Path, manifest: Path, output: Path) -> None:
    files = json.loads(manifest.read_text())["files"]
    if len(files) != 7060:
        raise ValueError("Unexpected kernel seed file count")
    directories = {PurePosixPath(".")}
    for name in files:
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or str(relative) != name:
            raise ValueError("Invalid kernel seed manifest path")
        directories.update(relative.parents)

    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    total_bytes = 0
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            path = PurePosixPath(member.name)
            if (path.is_absolute() or ".." in path.parts
                    or not path.parts or path.parts[0] != "kernel_seed"):
                raise ValueError("Invalid kernel seed archive path")
            relative = path.relative_to("kernel_seed")
            if member.isdir():
                if relative not in directories:
                    raise ValueError("Unexpected kernel seed directory")
                continue
            name = str(relative)
            if not member.isfile() or name not in files or name in seen:
                raise ValueError("Unexpected or duplicate kernel seed file")
            total_bytes += member.size
            if total_bytes > 338335385:
                raise ValueError("Kernel seed archive exceeds its declared size")
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with source.extractfile(member) as stream, destination.open("xb") as target:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
                    target.write(chunk)
            if destination.stat().st_size != member.size or digest.hexdigest() != files[name]:
                raise ValueError("Kernel seed file length or SHA-256 mismatch")
            destination.chmod(0o644)
            seen.add(name)
    if seen != set(files) or total_bytes != 338335385:
        raise ValueError("Kernel seed archive file map or size mismatch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    install(args.archive, args.manifest, args.output)


if __name__ == "__main__":
    main()
