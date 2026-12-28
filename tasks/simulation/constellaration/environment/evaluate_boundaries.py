#!/usr/bin/env python3
"""Authoritative local batch evaluator for ConStellaration P2/P3 boundaries.

This is an agent-visible convenience wrapper around the pinned public
``constellaration`` package.  It contains no reference boundaries and no
optimizer.  Every candidate first passes the same fixed shape gate as final
submission, then is recomputed with the upstream default high-fidelity
settings, in a fresh process, with exception isolation and a hard
per-candidate wall timeout.  The report exposes the exact normalized
constraint violations used by the public P2/P3 problem definitions.

Examples::

    python evaluate_boundaries.py --problem p2 \
      work/p2_candidate.json --output work/p2_high_fidelity.json

    python evaluate_boundaries.py --problem p3 --workers 16 \
      work/candidates/*.json --output work/p3_high_fidelity.json

A positional JSON file may contain one boundary object or a list of boundary
objects.  Boundaries that become identical after public-interface normalization
are evaluated once.  For P3 the report also contains the feasible-set
hypervolume and nondominated candidate indices; the final submission cap
remains 32 and selection is deliberately left to the solver.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import multiprocessing
import os
import platform
import tempfile
import time
from functools import cache
from pathlib import Path

REPORT_SCHEMA_VERSION = "constellaration-boundary-evaluation/v1"
RECOMMENDED_MAX_WORKERS = 48
NUMERIC_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

P2_CONSTRAINTS = (
    "aspect_ratio",
    "edge_transform_per_field_period",
    "log10_qi",
    "edge_magnetic_mirror_ratio",
    "max_elongation",
)
P3_CONSTRAINTS = (
    "edge_transform_per_field_period",
    "log10_qi",
    "edge_magnetic_mirror_ratio",
    "bad_curvature_flux_compression",
    "vacuum_well",
)


@cache
def _public_interface():
    """Load the sibling public interface without importing agent modules.

    The interface owns the public submission boundary contract.  Reusing its
    normalizer here prevents the local evaluator from spending a high-fidelity
    run on a boundary that final scoring would reject at the shape gate.
    """
    path = Path(__file__).with_name("interface.py")
    spec = importlib.util.spec_from_file_location(
        "_task_constellaration_public_interface", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load fixed boundary interface at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pin_numeric_threads() -> None:
    """Match the grader's one-numeric-thread-per-boundary environment."""
    for name in NUMERIC_THREAD_ENV_VARS:
        os.environ[name] = "1"


def _canonical_hash(boundary: dict) -> str:
    """SHA256 of an interface-normalized boundary object."""
    raw = json.dumps(boundary, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_strict_json(path: Path):
    """Boundedly decode one candidate file with the public JSON rules.

    The final artifact gate rejects duplicate object keys and non-standard
    ``NaN``/``Infinity`` constants before boundary normalization.  The local
    helper must do the same so it cannot report a candidate as usable when the
    canonical submission would be rejected before physics scoring.
    """
    limit = int(_public_interface().MAX_SUBMISSION_BYTES)
    if path.stat().st_size > limit:
        raise ValueError(f"{path}: exceeds the {limit}-byte public cap")
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{path}: exceeds the {limit}-byte public cap")
    try:
        return _public_interface().decode_submission_json(raw)
    except Exception as exc:
        raise ValueError(f"{path}: invalid strict JSON: {exc}") from exc


def _load_candidates(paths: list[str], limit: int) -> tuple[list[dict], list[dict]]:
    """Load, fixed-interface-normalize, and deduplicate boundary objects."""
    candidates: list[dict] = []
    duplicates: list[dict] = []
    seen: dict[str, int] = {}
    for raw_path in paths:
        path = Path(raw_path)
        value = _load_strict_json(path)
        values = value if isinstance(value, list) else [value]
        for offset, boundary in enumerate(values):
            source = str(path) if not isinstance(value, list) else f"{path}[{offset}]"
            if not isinstance(boundary, dict):
                raise ValueError(f"{source}: expected a boundary object")
            boundary = _public_interface().normalize_boundary(boundary, source)
            digest = _canonical_hash(boundary)
            if digest in seen:
                duplicates.append({"source": source, "duplicate_of": seen[digest],
                                   "sha256": digest})
                continue
            seen[digest] = len(candidates)
            candidates.append({"source": source, "sha256": digest,
                               "boundary": boundary})
            if len(candidates) > limit:
                raise ValueError(f"more than --max-candidates={limit} unique boundaries")
    return candidates, duplicates


def _evaluate_child(boundary: dict, output_path: str) -> None:
    """Evaluate one boundary and atomically write its full metrics JSON."""
    _pin_numeric_threads()
    result: dict
    try:
        from constellaration import forward_model
        from constellaration.geometry import surface_rz_fourier

        surface = surface_rz_fourier.SurfaceRZFourier.model_validate(boundary)
        settings = forward_model.ConstellarationSettings.default_high_fidelity()
        metrics, _ = forward_model.forward_model(surface, settings=settings)
        result = {"ok": True, "metrics_json": metrics.model_dump_json()}
    except BaseException as exc:  # a bad equilibrium must not kill the batch
        result = {"ok": False,
                  "error": f"{type(exc).__name__}: {exc}"[:1000]}
    tmp = output_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, output_path)


def _run_batch(candidates: list[dict], workers: int, timeout: float,
               scratch: str) -> dict[int, dict]:
    """Run at most ``workers`` fresh processes with per-process deadlines."""
    _pin_numeric_threads()
    ctx = multiprocessing.get_context("spawn")
    pending = list(range(len(candidates)))
    running: list[tuple[multiprocessing.Process, int, float, str]] = []
    results: dict[int, dict] = {}

    def collect(proc: multiprocessing.Process, index: int, path: str) -> None:
        proc.join()
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    results[index] = json.load(f)
                return
            except (OSError, json.JSONDecodeError):
                pass
        results[index] = {"ok": False,
                          "error": f"worker died (exitcode={proc.exitcode})"}

    while pending or running:
        while pending and len(running) < workers:
            index = pending.pop(0)
            result_path = os.path.join(scratch, f"result_{index:04d}.json")
            proc = ctx.Process(target=_evaluate_child,
                               args=(candidates[index]["boundary"], result_path),
                               daemon=True)
            proc.start()
            print(f"[evaluate] start {index} pid={proc.pid} "
                  f"source={candidates[index]['source']}", flush=True)
            running.append((proc, index, time.monotonic() + timeout, result_path))

        active = []
        for proc, index, deadline, result_path in running:
            if not proc.is_alive():
                collect(proc, index, result_path)
            elif time.monotonic() > deadline:
                proc.terminate()
                proc.join(5)
                if proc.is_alive():
                    proc.kill()
                    proc.join(5)
                results[index] = {"ok": False, "timeout": True,
                                  "error": "per-boundary timeout"}
                print(f"[evaluate] timeout {index}", flush=True)
            else:
                active.append((proc, index, deadline, result_path))
        running = active
        if running:
            time.sleep(0.2)
    return results


def _nonfinite_label(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return "+inf" if value > 0.0 else "-inf"


def _require_finite(value, where: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{where} is non-finite ({_nonfinite_label(value)})")
    return value


def _strict_diagnostics(names: tuple[str, ...], values) -> tuple[dict, dict]:
    """Return strict-JSON diagnostics plus explicit non-finite spellings."""
    values = [float(value) for value in values]
    if len(values) != len(names):
        raise ValueError(
            f"problem returned {len(values)} constraint violations; "
            f"expected {len(names)}"
        )
    finite_or_null: dict[str, float | None] = {}
    nonfinite: dict[str, str] = {}
    for name, value in zip(names, values):
        if math.isfinite(value):
            finite_or_null[name] = value
        else:
            finite_or_null[name] = None
            nonfinite[name] = _nonfinite_label(value)
    return finite_or_null, nonfinite


def _metric_summary(metrics) -> tuple[dict, dict]:
    fields = (
        "minimum_normalized_magnetic_gradient_scale_length",
        "aspect_ratio",
        "edge_rotational_transform_over_n_field_periods",
        "qi",
        "edge_magnetic_mirror_ratio",
        "max_elongation",
        "flux_compression_in_regions_of_bad_curvature",
        "vacuum_well",
    )
    out: dict[str, float | None] = {}
    nonfinite: dict[str, str] = {}
    for name in fields:
        value = getattr(metrics, name, None)
        if value is None:
            out[name] = None
        else:
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                out[name] = None
            else:
                if math.isfinite(numeric):
                    out[name] = numeric
                else:
                    out[name] = None
                    nonfinite[name] = _nonfinite_label(numeric)
    return out, nonfinite


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return "unknown"


def _software_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "constellaration": _package_version("constellaration"),
        "vmecpp": _package_version("vmecpp"),
    }


def _nondominated_p3(results: list[dict]) -> list[int]:
    feasible = [r for r in results if r.get("status") == "evaluated"
                and r.get("feasible")]
    keep: list[int] = []
    for candidate in feasible:
        c_l, c_a = candidate["objectives"]
        dominated = False
        for other in feasible:
            if other is candidate:
                continue
            o_l, o_a = other["objectives"]
            if o_l >= c_l and o_a <= c_a and (o_l > c_l or o_a < c_a):
                dominated = True
                break
        if not dominated:
            keep.append(int(candidate["index"]))
    return keep


def build_report(problem_name: str, candidates: list[dict], raw: dict[int, dict],
                 duplicates: list[dict], wall: float, *, workers: int = 1,
                 timeout: float = 1800.0, max_candidates: int = 256) -> dict:
    from constellaration import forward_model, problems

    problem = (problems.SimpleToBuildQIStellarator() if problem_name == "p2"
               else problems.MHDStableQIStellarator())
    constraint_names = P2_CONSTRAINTS if problem_name == "p2" else P3_CONSTRAINTS
    rows: list[dict] = []
    successful_metrics = []
    for index, candidate in enumerate(candidates):
        base = {"index": index, "source": candidate["source"],
                "sha256": candidate["sha256"]}
        item = raw.get(index) or {"ok": False, "error": "no worker result"}
        if not item.get("ok"):
            base.update({"status": "timeout" if item.get("timeout") else "error",
                         "feasible": False, "error": str(item.get("error", ""))[:1000]})
            rows.append(base)
            continue
        try:
            metrics = forward_model.ConstellarationMetrics.model_validate_json(
                item["metrics_json"])
            violations, violation_nonfinite = _strict_diagnostics(
                constraint_names,
                problem._normalized_constraint_violations(metrics),
            )
            feasible = bool(problem.is_feasible(metrics))
            max_violation = _require_finite(
                problem.compute_feasibility(metrics),
                "max normalized constraint violation",
            )
            summary, metric_nonfinite = _metric_summary(metrics)
            if problem_name == "p2":
                objective, _ = problem.get_objective(metrics)
                objective = _require_finite(objective, "P2 objective")
                score = (_require_finite(problem._score(metrics), "P2 score")
                         if feasible else 0.0)
                objective_fields = {"objectives": [objective], "score": score}
            else:
                objectives = problem.get_objectives(metrics)
                if len(objectives) != 2:
                    raise ValueError(
                        f"P3 returned {len(objectives)} objectives; expected 2"
                    )
                objective_fields = {
                    "objectives": [
                        _require_finite(objectives[0][0], "P3 L_gradB objective"),
                        _require_finite(objectives[1][0], "P3 aspect-ratio objective"),
                    ]
                }
            base.update(objective_fields)
            base.update({
                "status": "evaluated",
                "feasible": feasible,
                "max_normalized_constraint_violation": max_violation,
                "normalized_constraint_violations": violations,
                "normalized_constraint_nonfinite": violation_nonfinite,
                "metrics": summary,
                "metrics_nonfinite": metric_nonfinite,
                "error": "",
            })
            successful_metrics.append((index, metrics))
        except BaseException as exc:
            base.update({"status": "error", "feasible": False,
                         "error": f"reporting: {type(exc).__name__}: {exc}"[:1000]})
        rows.append(base)

    evaluated = [row for row in rows if row.get("status") == "evaluated"]
    feasible_rows = [row for row in evaluated if row.get("feasible")]
    ranking = sorted(
        (int(row["index"]) for row in evaluated),
        key=lambda i: (
            not bool(rows[i].get("feasible")),
            float(rows[i].get("max_normalized_constraint_violation", math.inf)),
            -float(rows[i].get("objectives", [0.0])[0]),
        ),
    )
    aggregate = {
        "n_unique": len(candidates),
        "n_duplicates_skipped": len(duplicates),
        "n_evaluated": len(evaluated),
        "n_failed": len(candidates) - len(evaluated),
        "n_feasible": len(feasible_rows),
        "diagnostic_order_by_feasibility_margin_then_lgradb": ranking,
        "diagnostic_order_note": (
            "Feasibility diagnostic only. For P3 this is not a Pareto, "
            "hypervolume-contribution, or final-set selection ranking."
        ),
    }
    if problem_name == "p2":
        aggregate["best_score"] = max((float(r.get("score", 0.0))
                                       for r in feasible_rows), default=0.0)
    else:
        metrics_for_hv = [metrics for _, metrics in successful_metrics]
        hypervolume = (float(problem._score(metrics_for_hv))
                       if metrics_for_hv else 0.0)
        if math.isfinite(hypervolume):
            aggregate["hypervolume"] = hypervolume
            aggregate["hypervolume_nonfinite"] = ""
        else:
            aggregate["hypervolume"] = None
            aggregate["hypervolume_nonfinite"] = _nonfinite_label(hypervolume)
        aggregate["nondominated_feasible_indices"] = _nondominated_p3(rows)

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "problem": problem_name,
        "fidelity": "default_high_fidelity",
        "feasibility_tolerance": 0.01,
        "evaluation_config": {
            "workers": int(workers),
            "per_boundary_timeout_sec": float(timeout),
            "max_candidates": int(max_candidates),
        },
        "software_versions": _software_versions(),
        "wall_sec": round(wall, 3),
        "aggregate": aggregate,
        "duplicates": duplicates,
        "results": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="boundary JSON objects or lists")
    parser.add_argument("--problem", choices=("p2", "p3"), required=True)
    parser.add_argument("--workers", type=int,
                        default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--timeout", type=float, default=1800.0,
                        help="hard wall seconds per boundary (default: 1800)")
    parser.add_argument("--max-candidates", type=int, default=256)
    parser.add_argument("--output", required=True, help="JSON report path")
    args = parser.parse_args()
    if (args.workers < 1 or not math.isfinite(args.timeout)
            or args.timeout <= 0 or args.max_candidates < 1):
        parser.error("workers, timeout, and max-candidates must be finite and positive")
    if args.workers > RECOMMENDED_MAX_WORKERS:
        print(
            f"[evaluate] warning: --workers={args.workers} exceeds the "
            f"recommended task maximum {RECOMMENDED_MAX_WORKERS}; each "
            "high-fidelity boundary may use about 3 GiB RAM",
            flush=True,
        )

    try:
        candidates, duplicates = _load_candidates(args.paths, args.max_candidates)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not candidates:
        parser.error("no unique boundary objects found")
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="constel_local_eval_") as scratch:
        raw = _run_batch(candidates, args.workers, args.timeout, scratch)
    report = build_report(
        args.problem,
        candidates,
        raw,
        duplicates,
        time.monotonic() - start,
        workers=args.workers,
        timeout=args.timeout,
        max_candidates=args.max_candidates,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, output)
    aggregate = report["aggregate"]
    print(f"[evaluate] wrote {output}: evaluated={aggregate['n_evaluated']}/"
          f"{aggregate['n_unique']} feasible={aggregate['n_feasible']} "
          f"wall={report['wall_sec']:.1f}s")
    if args.problem == "p3":
        if aggregate["hypervolume"] is None:
            print("[evaluate] P3 hypervolume=non-finite "
                  f"({aggregate['hypervolume_nonfinite']})")
        else:
            print(f"[evaluate] P3 hypervolume={aggregate['hypervolume']:.9g}")
    else:
        print(f"[evaluate] best P2 score={aggregate['best_score']:.9g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
