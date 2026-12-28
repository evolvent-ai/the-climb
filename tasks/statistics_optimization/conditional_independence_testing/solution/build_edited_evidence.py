#!/usr/bin/env python3
"""Prepare and check restricted CIT evidence without starting a run or changing a release."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import edited_cit_v2 as edited
import sign_release as release
from build_production_evidence import _pinned_image


def save_new(path, data):
    edited.require(not path.resolve().is_relative_to(release.TASK.resolve()),
                   "write proposals outside the task")
    if path.exists() or path.is_symlink():
        edited.require(edited.regular(path) == data, "refusing to overwrite different evidence")
        return
    with path.open("xb") as f:
        f.write(data)


def check_sources(directory, rule):
    files = {name: edited.regular(directory / name) for name in (
        "cit-lineage.json", "cit-origin-checks.json", "config.yaml", "source-review.json", "pending_meta.yaml",
        *(stage + ".py" for stage in edited.SOURCES))}
    edited.check_source(files, rule)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    for name in ("inspect", "freeze", "check-freeze", "check-commitment", "collect", "verify"):
        cmd = commands.add_parser(name)
        if name in {"inspect", "freeze"}:
            cmd.add_argument("--source-dir", type=Path, required=True)
        else:
            cmd.add_argument("--edited-archive", type=Path, required=True)
        if name in {"collect", "verify", "check-commitment"}:
            cmd.add_argument("--image-digest-sha256", required=True)
        if name in {"collect", "verify"}:
            cmd.add_argument("--fixed-report", type=Path, required=True)
        if name in {"freeze", "collect", "verify"}:
            cmd.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    current = release._current_hashes()
    rule = edited.rule_for(release, current)
    if args.action in {"inspect", "freeze"}:
        check_sources(args.source_dir, rule)
        if args.action == "freeze":
            path = args.output_dir / "release_source_freeze.json"
            now = datetime.now(timezone.utc)
            stamp = edited.parse(edited.regular(path))["frozen_at_utc"] if path.exists() else now.isoformat()
            edited.require(edited.utc(stamp) <= now, "future source freeze")
            save_new(path, edited.pretty(edited.freeze(rule, current, stamp, release)))
        print("Source roles, edit digests, roster and installation verified.")
        return
    frozen, pin = edited.archive_freeze(args.edited_archive, rule, current, release)
    if args.action == "check-freeze":
        print("Source freeze readback matched. Authorised panel generation is separate.")
        return
    image = args.image_digest_sha256.removeprefix("sha256:")
    edited.require(edited.digest(image), "invalid image digest")
    _pinned_image(release.TASK, image)
    edited.archive_commitment(args.edited_archive, frozen, pin, current, image, release)
    if args.action == "check-commitment":
        print("Independent commitment readback and freeze order verified.")
        return
    report, pins = edited.reconstruct(args.edited_archive, release, image, args.fixed_report)
    if args.action == "verify":
        edited.require(edited.parse(edited.regular(edited.PINS_PATH)) == pins,
                       "archive pins not installed or stale")
        edited.validate_summary(report, release, current, image, edited.sha(edited.regular(args.fixed_report)),
                                report["formal_l3_metric"])
        for name, value in (("edited_archive_v2.json", pins), ("agent_calibration_v1.json", report)):
            edited.require(edited.regular(args.output_dir / name) == edited.pretty(value),
                           "proposal changed after collection")
        print("Approved pins and public summary match the restricted evidence. Release checks still apply.")
        return
    save_new(args.output_dir / "edited_archive_v2.json", edited.pretty(pins))
    save_new(args.output_dir / "agent_calibration_v1.json", edited.pretty(report))
    print("Prepared commitments and redacted qualification. No release state was changed.")


if __name__ == "__main__":
    main()
