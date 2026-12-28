"""Measure one preregistered panel in the immutable calibration image."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluator import TESTS, atomic_json, evaluate_candidate, summary
from evaluation_contract import bind_worker_to_parent, protocol_binding, select_resources, sha256
import final_panel
from release import reference_sources
from _solution.reference_bundle import materialize_bundle


def evaluate_reference(rung: str, ordinal: int, spec: dict,
                       panel: final_panel.ReleasePanel, output: Path, parent_pid: int) -> None:
    try:
        bind_worker_to_parent(parent_pid)
        select_resources(spec, ordinal, parallel=True)
        with tempfile.TemporaryDirectory(prefix="task_reference_") as temporary:
            app = Path(temporary)
            app.chmod(0o755)
            for source in (TESTS / "_handout").iterdir():
                if source.is_file():
                    shutil.copyfile(source, app / source.name)
            if rung != "baseline":
                materialize_bundle(TESTS / "_solution", rung, app)
            result = evaluate_candidate(str(app), audit_path=str(output / (rung + ".audit.json")),
                                        resources_prepared=True, panel=panel)
        atomic_json(output / (rung + ".json"), summary(result))
    except Exception as exc:
        atomic_json(output / (rung + ".json"), {
            "complete": False, "execution_ok": False,
            "error_type": type(exc).__name__, "message": str(exc),
        })
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--roots", type=Path, required=True)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    began = datetime.now(timezone.utc).isoformat()
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    plan = json.loads(args.plan.read_text())
    spec = json.loads((TESTS / "ladder/spec.json").read_text())
    sources = reference_sources(TESTS)
    protocol = protocol_binding(TESTS, spec)["sha256"]
    if sources != plan["sources"] or protocol != plan["protocol_sha256"]:
        raise ValueError("image differs from preregistered scientific source")
    if args.panel == "formal":
        panel = final_panel.load_release_panel()
        batches = (("L1",), ("L2",), ("baseline",), ("L3",))
    else:
        root = json.loads(args.roots.read_text())[args.panel]
        digest = final_panel.panel_fingerprint(root, panel_version=final_panel.PANEL_VERSION)
        panel = final_panel.ReleasePanel(final_panel.PANEL_VERSION, final_panel.GENERATOR_PANEL_VERSION,
                                         int(root, 16), digest)
        batches = (("L1",), ("L2",), ("L3",))
    if panel.fingerprint_sha256 != plan["panels"][args.panel]:
        raise ValueError("panel does not match the frozen scoring or validation sample")
    rungs = tuple(rung for batch in batches for rung in batch)
    context = multiprocessing.get_context("fork")
    processes = []
    for batch in batches:
        active = [context.Process(target=evaluate_reference, args=(rung, index, spec, panel, args.output, os.getpid()))
                  for index, rung in enumerate(batch)]
        batch_started = time.monotonic()
        try:
            for process in active:
                process.start()
            for process in active:
                process.join(timeout=max(0, spec["time_limit_sec"] + 150 - (time.monotonic() - batch_started)))
        finally:
            for process in active:
                if process.is_alive():
                    process.kill()
                    process.join(timeout=10)
        processes.extend(active)
    results = {rung: json.loads((args.output / (rung + ".json")).read_text())
               if (args.output / (rung + ".json")).exists() else {"complete": False}
               for rung in rungs}
    report = {
        "complete": all(process.exitcode == 0 for process in processes),
        "panel": args.panel, "panel_fingerprint_sha256": panel.fingerprint_sha256,
        "plan_sha256": sha256(args.plan), "image_digest": plan["image_digest"],
        "sources": sources, "protocol_sha256": protocol, "evaluations": results,
        "execution_batches": [list(batch) for batch in batches],
        "started_utc": began, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "wall_sec": time.monotonic() - started,
    }
    if args.panel == "confirmation":
        report["request"] = plan
    atomic_json(args.output / "report.json", report)
    print(json.dumps({"panel": args.panel, "complete": report["complete"], "wall_sec": report["wall_sec"]}))
    if not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
