"""Host-only evidence checks for the two general CIT edits. No evaluation or signing."""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import math
import re
import tarfile
from datetime import datetime, timedelta
from pathlib import Path

TASK = "frontierstats-shift-robust-cit"
KIND = "human_edited_reference"
PROTOCOL = "qualified_edited_sources_v2"
SELECTED = "public_v2"
ELIGIBLE = ("public_v1", SELECTED)
STAGES = ("archived_review", *ELIGIBLE)
SOURCES = (*STAGES, "previous_l3")
V2_SHA = "b730a2d4ee7cf2671c4db29ed764f2e7d9739fd09ea5f3d1f0fcf9b5722ad1c1"
RULE_PATH = Path(__file__).with_name("edited_sources_v2.json")
PINS_PATH = Path(__file__).with_name("edited_archive_v2.json")
PHASES = ("freeze", "commitment", "qualification")
REPOSITORY = "Jakumetsu/the-climb-bench-eval"
DESCRIPTIONS = (
    "Replace the specialised conditional randomisation model and fixed cut with "
    "symmetric covariate screening, pooled nuisance regressions, leverage adjustment "
    "and a joint wild bootstrap over four residual channels.",
    "Shrink screened effects, fit the residual scale, and combine three contrasts "
    "using conditional sign variance and a nonlocal prior. Keep seeded sign draws.",
)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def pretty(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def parse(data):
    def unique(pairs):
        result = dict(pairs)
        require(len(pairs) == len(result), "duplicate JSON field")
        return result

    value = json.loads(data, object_pairs_hook=unique)
    require(type(value) is dict, "expected one JSON object")
    canonical(value)  # Reject non-finite values even in nested objects.
    return value


def regular(path, limit=8_000_000):
    require(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= limit,
            "missing, linked or oversized evidence object")
    data = path.read_bytes()
    require(0 < len(data) <= limit, "evidence object size changed")
    return data


def digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def number(value, low=0, high=1):
    return type(value) in (int, float) and low <= value <= high and math.isfinite(value)


def utc(value):
    require(type(value) is str and re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)", value),
        "UTC timestamp required")
    stamp = datetime.fromisoformat(value)
    require(stamp.utcoffset() == timedelta(0), "UTC timestamp required")
    return stamp


def source_files(rule, stage):
    return {"candidate.py": rule["sources"][stage], "config.yaml": rule["config_sha256"]}


def edit(before, after, old_bytes, new_bytes):
    return b"".join(difflib.diff_bytes(
        difflib.unified_diff, old_bytes.splitlines(True), new_bytes.splitlines(True),
        fromfile=(before + "/candidate.py").encode(), tofile=(after + "/candidate.py").encode(),
        n=3, lineterm=b"\n"))


def source_rule(files):
    """Regenerate the public commitments from the original restricted indexes and snapshots."""
    expected = {"cit-origin-checks.json", "cit-lineage.json", "config.yaml", "source-review.json", "pending_meta.yaml",
                *(stage + ".py" for stage in SOURCES)}
    require(set(files) == expected, "incomplete or unexpected source dossier")
    origins = parse(files["cit-origin-checks.json"])
    lineage = parse(files["cit-lineage.json"])
    snapshots = {stage: sha(files[stage + ".py"]) for stage in SOURCES}
    config = sha(files["config.yaml"])
    require(snapshots[SELECTED] == V2_SHA and len(set(snapshots.values())) == len(SOURCES)
            and lineage.get("version") == 1 and lineage.get("review_only") is True
            and lineage.get("native_qualification") is False and lineage.get("official") is False
            and lineage.get("source_sha256") == {**snapshots, "private_candidate": V2_SHA}
            and lineage.get("config_sha256") == config
            and lineage.get("record_sha256") == sha(files["cit-origin-checks.json"])
            and origins.get("official") is False,
            "source lineage, original configuration or source role changed")
    rows, checks = origins["rows"], lineage["checks"]
    require(len(rows) == len(checks) == 6 and len({r["model"] for r in rows}) == 6
            and sum(r["mode"] == "V" for r in rows) == 5
            and sum(len(r["artifacts"]) for r in rows) == 13,
            "source inventory differs")
    for row, check in zip(rows, checks, strict=True):
        submitted = row["artifacts"]
        require(set(submitted) in ({"candidate.py", "config.yaml"}, {"candidate.py", "config.yaml", "cit.py"})
                and all(digest(h) for h in [*submitted.values(), row["trajectory"], row["receipt"]])
                and row["confirmed"] and row["mode"] in {"V", "A"}
                and (row["mode"] == "V" or row["agent"] == row["assessed"])
                and row["agent"] == check["agent"] and row["assessed"] == check["verifier"]
                and check["replay"] is (row["mode"] == "V") and row["model"] == check["model"]
                and check["trajectory"] in {"identical", "equal_after_omitting_null_object_fields"}
                and check["submitted_artifacts"] == len(submitted)
                and check["source_match"] is False and submitted["candidate.py"] != V2_SHA
                and check["configuration_match"] is False and submitted["config.yaml"] != config,
                "original source or independent receipt binding differs")
    meta = parse(files["pending_meta.yaml"])
    require(meta["score"]["eligible"] is False and meta["score"]["signature_sha256"] is None
            and meta["score"]["source_sha256"] == meta["method"]["provenance"]["artifact_sha256"] == V2_SHA
            and meta["attributes"]["source_bundle_sha256"] == sha(canonical(
                {"candidate.py": V2_SHA, "config.yaml": config})), "unbound original metadata")
    projection = {"source": V2_SHA, "verdict": "accept"}
    require(parse(files["source-review.json"]) == projection, "source review is missing or stale")
    changes = [
        {"from": a, "to": b, "summary": summary,
         "diff_sha256": sha(edit(a, b, files[a + ".py"], files[b + ".py"]))}
        for a, b, summary in zip(STAGES[:-1], STAGES[1:], DESCRIPTIONS, strict=True)
    ]
    return {
        "schema_version": 1, "task": TASK, "source_kind": KIND, "execution_protocol": PROTOCOL,
        "lineage_sha256": sha(files["cit-lineage.json"]),
        "origin_checks_sha256": sha(files["cit-origin-checks.json"]),
        "source_review_sha256": sha(canonical(projection)),
        "pending_metadata_sha256": sha(files["pending_meta.yaml"]),
        "sources": snapshots, "changes": changes, "config_sha256": config,
        "roles": {
            "origin_count": 6, "origin_scope": "source evidence only",
            "excluded_history": "Seventh method excluded by user instruction before selection. Historical comparison only.",
            "archived_review": "superseded specialised method",
            "previous_l3": "configuration donor and historical comparison",
            "qualified_edits": list(ELIGIBLE), "selected": SELECTED,
        },
    }


def check_source(files, rule):
    require(canonical(source_rule(files)) == canonical(rule), "source evidence differs from the reviewed rule")


def check_installation(release, rule, current):
    frozen = source_files(rule, SELECTED)
    for directory in (release.TASK / "solution/L3", release.TESTS / "_solution/L3"):
        require(directory.is_dir() and not directory.is_symlink()
                and {p.name for p in directory.iterdir() if p.name != "__pycache__"} == set(frozen)
                and {name: sha(regular(directory / name)) for name in frozen} == frozen,
                "the edited candidate, configuration or mirror changed")
    require(frozen["candidate.py"] == current["l3_source_sha256"] == V2_SHA
            and sha(canonical(frozen)) == current["l3_bundle_sha256"],
            "edited source or complete bundle no longer matches")


def freeze(rule, current, timestamp, release):
    utc(timestamp)
    host_files = (
        "solution/sign_release.py", "solution/build_production_evidence.py",
        "solution/edited_cit_v2.py", "solution/build_edited_evidence.py",
        "solution/audit_roots_v11.json", "tests/ladder/evidence_manifest.json",
    )
    return {
        "schema_version": 1, "task": TASK, "execution_protocol": PROTOCOL,
        "frozen_at_utc": timestamp, "rule_sha256": sha(pretty(rule)), "execution_hashes": current,
        "host_files": {name: sha(regular(release.TASK / name)) for name in host_files},
        "trials": [{"trial_id": stage, "source_files": source_files(rule, stage)} for stage in ELIGIBLE],
    }


def readback(root, phase, roles):
    """Read exact local bytes staged under a verified immutable revision by the archive custodian."""
    require(root is not None and root.is_dir() and not root.is_symlink() and phase in PHASES,
            "managed readback directory required")
    raw = regular(root / (phase + ".json"), 1_000_000)
    index = parse(raw)
    revision = index.get("revision")
    require(set(index) == {"schema_version", "repository", "revision", "files"}
            and type(index["schema_version"]) is int and index["schema_version"] == 2
            and index["repository"] == REPOSITORY
            and type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision)
            and type(index["files"]) is list and len(index["files"]) == len(roles),
            "wrong immutable archive manifest")
    path = root
    for part in (revision, "archives", "objects"):
        path = path / part
        require(path.is_dir() and not path.is_symlink(), "missing managed archive directory")
    files = {}
    for item in index["files"]:
        role = item.get("install_path")
        key = item.get("sha256")
        require(set(item) == {"install_path", "sha256", "bytes", "path"}
                and role in roles and role not in files and digest(key)
                and item["path"] == "archives/objects/" + key
                and type(item["bytes"]) is int and 0 < item["bytes"] <= 8_000_000,
                "unexpected archive role or content address")
        data = regular(path / key)
        require(len(data) == item["bytes"] and sha(data) == key, "archive readback differs")
        files[role] = data
    require(set(files) == set(roles) and sum(map(len, files.values())) <= 64_000_000,
            "archive evidence incomplete or oversized")
    commitment = parse(regular(root / (phase + ".commit.json"), 4096))
    require(set(commitment) == {"revision", "created_at_utc"} and commitment["revision"] == revision,
            "missing archive commit readback for this revision")
    utc(commitment["created_at_utc"])
    return files, {**commitment, "manifest_sha256": sha(raw)}


def archived_after(event, pin):
    # The archive service may expose timestamps at whole-second resolution.
    stamp = utc(pin["created_at_utc"])
    require(stamp >= (event if stamp.microsecond else event.replace(microsecond=0)),
            "archive timestamp precedes its contents")


def follows_archive(event, pin):
    stamp = utc(pin["created_at_utc"])
    require((event if stamp.microsecond else event.replace(microsecond=0)) > stamp,
            "the previous archive revision must predate this event")


def independent(panel, release):
    audits = parse(regular(release.TASK / "solution/audit_roots_v11.json"))
    roots = audits["root_fingerprints_sha256"]
    require(len(set(roots)) == len(roots) == 5 and all(map(digest, roots))
            and digest(panel) and panel not in roots
            and panel != release.final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256,
            "qualification must use a separate panel")


def check_commitment(commit, frozen_bytes, freeze_pin, current, image_digest, release):
    panel = commit["fingerprint_sha256"]
    independent(panel, release)
    follows_archive(utc(commit["generated_at_utc"]), freeze_pin)
    require(type(commit.get("schema_version")) is int
            and utc(commit["generated_at_utc"]) > utc(parse(frozen_bytes)["frozen_at_utc"])
            and digest(image_digest) and commit == {
                "schema_version": 1, "task": TASK,
                "source_freeze_sha256": sha(frozen_bytes), "freeze_archive": freeze_pin,
                "fingerprint_sha256": panel, "generated_at_utc": commit["generated_at_utc"],
                "protocol_sha256": current["protocol_sha256"], "image_digest_sha256": image_digest,
            }, "panel commitment must follow and bind the immutable source freeze")


def archive_source(data, expected):
    found = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for entry in archive:
            require(entry.isfile() and entry.name in expected and entry.name not in found
                    and 0 < entry.size <= 1_000_000, "unexpected captured source member")
            found[entry.name] = sha(archive.extractfile(entry).read())
    require(found == expected, "captured candidate/configuration do not match the frozen attempt")


def check_score(score, profile):
    from metrics import MIN_MEAN_POWER

    keys = ("metric", "mean_power", "worst_decile_power", "utility", "correctness", "validity")
    require(all(number(score.get(k)) for k in keys)
            and score["correctness"] in (0, 1) and score["validity"] in (0, 1)
            and type(score["strict_validity"]) is int and score["strict_validity"] == 1
            and score["validity_group_count"] == len(profile["sample_sizes"])
            and score["simultaneous_checks"] == profile["simultaneous_checks"]
            and (not score["validity"] or score["worst_validity_margin"] <= 1e-15),
            "qualification missing the current simultaneous validity screen")
    require(set(score["families"]) ==
            {k.removeprefix("family:") for k in profile["sample_sizes"] if k.startswith("family:")},
            "qualification family labels differ")
    powers = sorted(f["power"] for f in score["families"].values()
                    if f.get("alt_reps") == 256 and f.get("null_reps") == 1000)
    require(len(powers) == len(score["families"]) == 20 and all(number(p) for p in powers)
            and all((256 * p).is_integer() for p in map(float, powers))
            and score["mean_power"] == sum(powers) / 20
            and score["worst_decile_power"] == sum(powers[:2]) / 2,
            "qualification family powers do not reproduce the summary")
    utility = .65 * score["mean_power"] + .35 * score["worst_decile_power"]
    value = utility if (score["correctness"] and score["validity"]
                        and score["mean_power"] >= MIN_MEAN_POWER) else 0.0
    require(score["utility"] == utility and score["metric"] == value,
            "qualification utility or gated metric differs")


def check_plan(plan, image, generated):
    require(plan.get("image") == image
            and all(type(plan.get(k)) is int and plan[k] == v for k, v in {
                "cpu_request": 4, "cpu_limit": 4, "memory_request_mb": 16384, "memory_limit_mb": 16384,
            }.items())
            and utc(plan["started_utc"]) > utc(generated),
            "qualification image, allocation or planning order differs")


def measure(files, stage, rule, release, current, commit, image):
    from evaluation_contract import NUMERIC_ENVIRONMENT

    plan_raw, result_raw, archive = (files[stage + "/" + name]
                                     for name in ("plan.json", "result.json", "measurement.source.tar.gz"))
    result, plan = parse(result_raw), parse(plan_raw)
    check_plan(plan, image, commit["generated_at_utc"])
    expected = source_files(rule, stage)
    archive_source(archive, expected)
    panel = release.final_panel
    count = panel.EXPECTED_CASES
    manifest = {
        "schema_version": 1, "panel_version": panel.PANEL_VERSION,
        "suite_version": panel.SUITE_VERSION, "phase": "final",
        "panel_fingerprint_sha256": commit["fingerprint_sha256"],
        "generator_revision_sha256": current["generator_revision_sha256"],
        "blocks": panel.PANEL_BLOCKS, "cases": count, "formal_null": 20_000,
        "formal_alternative": 5120, "stress_null": 128, "stress_alternative": 128,
        "redacted": ["root_seed", "block_seeds", "candidate_seeds", "truth"],
    }
    manifest["audit_fingerprint_sha256"] = sha(canonical(manifest))
    wall = result["wall_sec"]
    require(result.get("status") == "complete" and result.get("phase") == "final"
            and result.get("completed_cases") == count and number(wall, 180, 5400)
            and result.get("run") == {"status": "ok", "output_count": count, "elapsed_s": wall}
            and result.get("panel_fingerprint_sha256") == commit["fingerprint_sha256"]
            and result.get("protocol_sha256") == current["protocol_sha256"]
            and result.get("source_files") == expected
            and result.get("source_sha256") == sha(canonical(expected))
            and result.get("source_archive_sha256") == sha(archive)
            and digest(result.get("input_sha256")) and digest(result.get("output_sha256"))
            and result.get("resources") == {
                "cpus": 4, "jail_workers": 4, "numeric_environment": NUMERIC_ENVIRONMENT}
            and canonical(result["manifest"]) == canonical(manifest),
            "incomplete qualification or stale panel, source, resources or protocol")
    score = result["score"]
    check_score(score, parse(regular(release.TESTS / "validity_reference.json")))
    return {
        "trial_id": stage, "candidate_source_sha256": expected["candidate.py"],
        "source_bundle_sha256": result["source_sha256"], "source_archive_sha256": sha(archive),
        "qualification_receipt_sha256": sha(result_raw), "plan_sha256": sha(plan_raw),
        "qualification_cases": count, "qualification_metric": score["metric"],
        "qualification_validity": score["validity"], "qualification_correctness": score["correctness"],
        "input_sha256": result["input_sha256"], "output_sha256": result["output_sha256"],
        "wall_sec": wall, "started_utc": plan["started_utc"],
    }


def strongest(runs, rule, generated, count):
    require(type(runs) is list and [row["trial_id"] for row in runs] == list(ELIGIBLE),
            "qualification must retain every frozen attempt exactly once")
    require(len({r["input_sha256"] for r in runs}) == 1
            and len({r["qualification_receipt_sha256"] for r in runs}) == len(runs),
            "different inputs or duplicated receipts")
    for row in runs:
        expected = source_files(rule, row["trial_id"])
        require(row["candidate_source_sha256"] == expected["candidate.py"]
                and row["source_bundle_sha256"] == sha(canonical(expected))
                and all(digest(row[k]) for k in (
                    "source_archive_sha256", "qualification_receipt_sha256",
                    "plan_sha256", "input_sha256", "output_sha256"))
                and row["qualification_cases"] == count
                and utc(row["started_utc"]) > utc(generated)
                and number(row["wall_sec"], 180, 5400)
                and number(row["qualification_metric"])
                and all(number(row[k]) and row[k] in (0, 1)
                        for k in ("qualification_validity", "qualification_correctness")),
                "incomplete qualification evidence")
    selected = runs[ELIGIBLE.index(SELECTED)]
    require(selected["qualification_correctness"] == selected["qualification_validity"] == 1
            and selected["qualification_metric"] > 0
            and all(x["qualification_metric"] <= selected["qualification_metric"] for x in runs),
            "v2 is not the strongest qualified edit")


def rule_for(release, current):
    raw = regular(RULE_PATH)
    rule = parse(raw)
    require(sha(raw) == release.EDITED_RULE_SHA256 and raw == pretty(rule),
            "unreviewed source policy")
    check_installation(release, rule, current)
    return rule


def archive_freeze(root, rule, current, release):
    files, pin = readback(root, "freeze", {
        "cit-lineage.json", "cit-origin-checks.json", "source-review.json",
        "config.yaml", "pending_meta.yaml", "release_source_freeze.json", *(stage + ".py" for stage in SOURCES),
    })
    frozen = files.pop("release_source_freeze.json")
    check_source(files, rule)
    timestamp = parse(frozen)["frozen_at_utc"]
    archived_after(utc(timestamp), pin)
    observed = parse(frozen)
    installed = freeze(rule, current, timestamp, release)
    if canonical(observed) != canonical(installed):
        # Source selection preceded the new, independent audit sample.
        # Require the exact archived qualification and the exact reviewed
        # host revision. No method, trial, protocol or original file is replaced.
        revision = parse(regular(RULE_PATH.with_name("audit_host_revision.json")))
        require(sha(frozen) == revision["original_freeze_sha256"]
                and sha(regular(RULE_PATH.with_name("audit_roots_v11_r2.json")))
                == revision["audit_manifest_sha256"], "different qualification or audit sample")
        original_host = observed["host_files"]
        current_host = installed["host_files"]
        require({k for k in current_host if current_host[k] != original_host.get(k)}
                == {"solution/sign_release.py", "solution/edited_cit_v2.py"}
                and current_host.keys() == original_host.keys()
                and current_host == revision["reviewed_host_files"]
                and {k: v for k, v in observed.items() if k != "host_files"}
                == {k: v for k, v in installed.items() if k != "host_files"},
                "stale source freeze or changed roster")
    return frozen, pin


def archive_commitment(root, frozen, freeze_pin, current, image_digest, release):
    files, pin = readback(root, "commitment", {"qualification_commitment.json"})
    raw = files["qualification_commitment.json"]
    check_commitment(parse(raw), frozen, freeze_pin, current, image_digest, release)
    archived_after(utc(parse(raw)["generated_at_utc"]), pin)
    require(pin["revision"] != freeze_pin["revision"], "commitment must follow source archive")
    return raw, pin


def archive_qualification(root, rule, current, commit, image, release):
    roles = {stage + "/" + name for stage in ELIGIBLE
             for name in ("plan.json", "result.json", "measurement.source.tar.gz")}
    files, pin = readback(root, "qualification", roles | {"l3_independent_review.json"})
    runs = [measure(files, stage, rule, release, current, commit, image) for stage in ELIGIBLE]
    strongest(runs, rule, commit["generated_at_utc"], release.final_panel.EXPECTED_CASES)
    review = files["l3_independent_review.json"]
    release._validate_l3_review(parse(review), V2_SHA)
    return runs, sha(review), pin


def reconstruct(root, release, image_digest, formal_path):
    """Derive a redacted report from the readback, without writing any release state."""
    from build_production_evidence import _pinned_image

    image = _pinned_image(release.TASK, image_digest)
    current = release._current_hashes()
    rule = rule_for(release, current)
    formal = regular(formal_path)
    row = release._validate_report(parse(formal), 1, image_digest)[0]
    require(row["panel_fingerprint_sha256"] == release.final_panel.EXPECTED_PANEL_FINGERPRINT_SHA256
            and row["panel_version"] == release.final_panel.PANEL_VERSION,
            "invalid formal panel")
    frozen, first = archive_freeze(root, rule, current, release)
    commitment, second = archive_commitment(root, frozen, first, current, image_digest, release)
    commit = parse(commitment)
    runs, review, last = archive_qualification(root, rule, current, commit, image, release)
    for run in runs:
        start = utc(run["started_utc"])
        follows_archive(start, second)
        archived_after(start + timedelta(seconds=run["wall_sec"]), last)
    require(len({p["revision"] for p in (first, second, last)}) == 3,
            "qualification needs a later immutable readback")
    require(runs[0]["input_sha256"] != row["L3"]["input_sha256"],
            "qualification reused formal inputs")
    summary = {
        "schema_version": 3, "task": TASK, "execution_protocol": PROTOCOL, "source_kind": KIND,
        "decision": "passed", "rule_sha256": sha(pretty(rule)), "selected_trial_id": SELECTED,
        "image_digest_sha256": image_digest, "formal_report_sha256": sha(formal),
        "formal_l3_metric": float(row["L3"]["metric"]), "execution_hashes": current,
        "l3_independent_review_sha256": review,
        "qualification": {
            "protocol_sha256": current["protocol_sha256"],
            "panel_fingerprint_sha256": commit["fingerprint_sha256"],
            "source_freeze_manifest_sha256": sha(frozen), "commitment_sha256": sha(commitment),
            "frozen_at_utc": parse(frozen)["frozen_at_utc"], "generated_at_utc": commit["generated_at_utc"],
        },
        "runs": runs,
    }
    pins = {
        "schema_version": 1, "task": TASK, "repository": REPOSITORY,
        "archives": dict(zip(PHASES, (first, second, last), strict=True)),
        "report_sha256": sha(pretty(summary)),
    }
    return summary, pins


def validate_summary(report, release, current, image_digest, formal_sha256, metric):
    """Check an installed commitment. Actual signing additionally reconstructs the whole readback."""
    rule = rule_for(release, current)
    pins = parse(regular(PINS_PATH))
    require(pins["schema_version"] == 1 and pins["task"] == TASK and pins["repository"] == REPOSITORY
            and pins["report_sha256"] == sha(pretty(report))
            and set(pins["archives"]) == set(PHASES)
            and len({x["revision"] for x in pins["archives"].values()}) == 3
            and all(re.fullmatch("[0-9a-f]{40}", x["revision"]) and digest(x["manifest_sha256"])
                    for x in pins["archives"].values()),
            "missing or stale edited archive commitments")
    q = report["qualification"]
    require(set(report) == {
                "schema_version", "task", "execution_protocol", "source_kind", "decision",
                "rule_sha256", "selected_trial_id", "image_digest_sha256", "formal_report_sha256",
                "formal_l3_metric", "execution_hashes", "l3_independent_review_sha256",
                "qualification", "runs"}
            and report.get("schema_version") == 3 and report.get("task") == TASK
            and report.get("execution_protocol") == PROTOCOL and report.get("source_kind") == KIND
            and report.get("decision") == "passed" and report.get("selected_trial_id") == SELECTED
            and report.get("rule_sha256") == sha(pretty(rule))
            and digest(image_digest) and report.get("image_digest_sha256") == image_digest
            and digest(formal_sha256) and report.get("formal_report_sha256") == formal_sha256
            and number(report.get("formal_l3_metric")) and report["formal_l3_metric"] == metric
            and report.get("execution_hashes") == current
            and digest(report.get("l3_independent_review_sha256"))
            and q["protocol_sha256"] == current["protocol_sha256"]
            and digest(q["source_freeze_manifest_sha256"]) and digest(q["commitment_sha256"])
            and utc(q["generated_at_utc"]) > utc(q["frozen_at_utc"]),
            "edited report does not bind current measurements or source history")
    independent(q["panel_fingerprint_sha256"], release)
    strongest(report["runs"], rule, q["generated_at_utc"], release.final_panel.EXPECTED_CASES)
    archive = pins["archives"]
    archived_after(utc(q["frozen_at_utc"]), archive["freeze"])
    follows_archive(utc(q["generated_at_utc"]), archive["freeze"])
    archived_after(utc(q["generated_at_utc"]), archive["commitment"])
    for run in report["runs"]:
        start = utc(run["started_utc"])
        follows_archive(start, archive["commitment"])
        archived_after(start + timedelta(seconds=run["wall_sec"]), archive["qualification"])


def check_before_signing(args, report, image_digest, release, audit_rows):
    rebuilt, expected = reconstruct(args.edited_archive, release, image_digest, args.fixed_report)
    require(canonical(parse(regular(PINS_PATH))) == canonical(expected)
            and canonical(report) == canonical(rebuilt)
            and regular(args.agent_calibration) == pretty(rebuilt)
            and sha(regular(args.l3_review)) == rebuilt["l3_independent_review_sha256"],
            "edited evidence differs from the committed independent review or archive readback")
    panel = rebuilt["qualification"]["panel_fingerprint_sha256"]
    inputs = rebuilt["runs"][0]["input_sha256"]
    require(all(row.get("panel_fingerprint_sha256") != panel and row["L3"]["input_sha256"] != inputs
                for row in audit_rows), "qualification reused an audit panel or input")
