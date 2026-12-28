# ConStellaration grader eval driver: root-owned grader code staged with the
# rest of tests/pipeline/, launched by step_3_scorer.py under the pinned
# grader venv with a scrubbed env and fixed interpreter. Stdout is discarded
# by the parent (vmecpp is chatty); results travel via per-task JSON files.
import json
import math
import multiprocessing
import os
import signal
import sys
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")


def _reject_json_constant(token):
    raise ValueError("non-finite JSON constant: %s" % token)


def _strict_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON object key: %s" % key)
        obj[key] = value
    return obj


def _strict_json_load_file(path):
    with open(path) as f:
        return json.load(
            f,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_strict_object,
        )


def _eval_one(kind, boundary_dict, out_path):
    """Child body: evaluate ONE boundary, write one small result JSON.

    P2 -> the official single-objective evaluate (objective/feasibility/score).
    P3 -> the forward model only; metrics travel back as pydantic JSON and the
    driver aggregates the set hypervolume with the official scorer.
    """
    res = {"ok": False, "error": ""}
    # Import failure = broken GRADER venv, not a bad boundary: flagged
    # separately so the parent fails closed (valid=0) instead of silently
    # zeroing the submission.
    try:
        from constellaration import forward_model, problems
        from constellaration.geometry import surface_rz_fourier
    except BaseException as exc:  # noqa: BLE001
        res = {"ok": False, "grader_import_error":
               ("%s: %s" % (type(exc).__name__, exc))[:500]}
    else:
        try:
            boundary = surface_rz_fourier.SurfaceRZFourier.model_validate(boundary_dict)
            if kind == "p2":
                ev = problems.SimpleToBuildQIStellarator().evaluate(boundary)
                values = {
                    "score": float(ev.score),
                    "objective": float(ev.objective),
                    "feasibility": float(ev.feasibility),
                }
                nonfinite = [name for name, value in values.items()
                             if not math.isfinite(value)]
                if nonfinite:
                    res = {"ok": False, "error":
                           "non-finite P2 evaluation result: %s" %
                           ", ".join(nonfinite)}
                else:
                    res = {"ok": True, **values}
            else:  # p3 forward pass
                settings = forward_model.ConstellarationSettings.default_high_fidelity()
                metrics, _ = forward_model.forward_model(boundary, settings=settings)
                res = {"ok": True, "metrics_json": metrics.model_dump_json()}
        except BaseException as exc:  # noqa: BLE001 — a bad boundary must not kill the driver
            res = {"ok": False, "error": ("%s: %s" % (type(exc).__name__, exc))[:500]}
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, allow_nan=False)
    os.replace(tmp, out_path)  # atomic: a killed child leaves no partial JSON


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)
    tasks = list(spec["tasks"])
    workers = max(1, int(spec["workers"]))
    timeout = float(spec["per_boundary_timeout_sec"])
    scratch = spec["scratch_dir"]

    ctx = multiprocessing.get_context("spawn")  # fresh interpreter per boundary
    pending = list(tasks)
    running = []  # mutable [proc, task, deadline, result_path] records
    results = {}

    def _terminate_running():
        """Bounded cleanup for a direct SIGTERM from the trusted parent.

        The driver deliberately remains in the loop-test request's inherited
        process group, so oracle cancel/timeout can SIGKILL the complete tree.
        This handler covers the narrower scorer-internal outer timeout, where
        the parent terminates only this driver and expects it to reap workers.
        """
        current = list(running)
        for child, _task, _deadline, _result_path in current:
            if child.pid is not None and child.is_alive():
                child.terminate()
        deadline = time.monotonic() + 5.0
        for child, _task, _deadline, _result_path in current:
            if child.pid is not None:
                child.join(max(0.0, deadline - time.monotonic()))
        for child, _task, _deadline, _result_path in current:
            if child.pid is not None and child.is_alive():
                child.kill()
        deadline = time.monotonic() + 5.0
        for child, _task, _deadline, _result_path in current:
            if child.pid is not None:
                child.join(max(0.0, deadline - time.monotonic()))

    def _handle_termination(signum, _frame):
        _terminate_running()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_termination)
    signal.signal(signal.SIGINT, _handle_termination)

    def _collect(proc, task, result_path):
        proc.join()
        if os.path.isfile(result_path):
            try:
                result = _strict_json_load_file(result_path)
                if not isinstance(result, dict):
                    raise ValueError("worker result is not an object")
                results[task["id"]] = result
                return
            except Exception:  # noqa: BLE001
                results[task["id"]] = {"ok": False, "error": "result unreadable"}
                return
        results[task["id"]] = {
            "ok": False,
            "error": "worker died (exitcode=%s)" % (proc.exitcode,),
        }

    while pending or running:
        while pending and len(running) < workers:
            task = pending.pop(0)
            result_path = os.path.join(scratch, "result_%s.json" % task["id"])
            proc = ctx.Process(target=_eval_one,
                               args=(task["kind"], task["boundary"], result_path),
                               daemon=True)
            # Publish the Process object before start(): if the trusted parent
            # sends SIGTERM in that narrow window, the handler either observes
            # no pid (nothing spawned) or a pid it can terminate and join.
            record = [proc, task, None, result_path]
            running.append(record)
            try:
                proc.start()
            except BaseException:
                running.remove(record)
                raise
            record[2] = time.monotonic() + timeout
            print("[driver] start %s pid=%s" % (task["id"], proc.pid),
                  file=sys.stderr, flush=True)
        still_running = []
        for proc, task, deadline, result_path in running:
            if not proc.is_alive():
                _collect(proc, task, result_path)
            elif time.monotonic() > deadline:
                # Per-boundary hard kill: SIGTERM, short grace, then SIGKILL.
                proc.terminate()
                proc.join(5)
                if proc.is_alive():
                    proc.kill()
                    proc.join(5)
                results[task["id"]] = {"ok": False, "timeout": True,
                                       "error": "per-boundary timeout"}
                print("[driver] timeout %s" % task["id"], file=sys.stderr, flush=True)
            else:
                still_running.append((proc, task, deadline, result_path))
        running = still_running
        if running:
            time.sleep(0.2)

    # --- P3 aggregation: official MHDStableQIStellarator scoring over the
    # surviving metrics. This is EXACTLY the tail of the official evaluate()
    # (objectives/feasibility per metric, then _score -> hypervolume), applied
    # to the boundaries whose forward pass succeeded.
    out = {"results": results, "p3_hypervolume": 0.0, "p3_feasible_count": 0,
           "p3_evaluated_count": 0, "driver_error": ""}
    p3_ids = [t["id"] for t in tasks if t["kind"] == "p3"]
    if p3_ids:
        try:
            from constellaration import forward_model, problems
            problem = problems.MHDStableQIStellarator()
            kept_metrics = []
            for tid in p3_ids:
                res = results.get(tid) or {}
                if not (res.get("ok") and res.get("metrics_json")):
                    continue
                try:
                    metrics = forward_model.ConstellarationMetrics.model_validate_json(
                        res["metrics_json"])
                    feasibility = float(problem.compute_feasibility(metrics))
                    if not math.isfinite(feasibility):
                        raise ValueError("non-finite P3 feasibility")
                    feasible = problem.is_feasible(metrics)
                    if type(feasible) is not bool:
                        raise TypeError("P3 feasible flag is not bool")
                    objective_rows = problem.get_objectives(metrics)
                    if not isinstance(objective_rows, (list, tuple)):
                        raise TypeError("P3 objectives are not a sequence")
                    objectives = []
                    for objective_index, row in enumerate(objective_rows):
                        if not isinstance(row, (list, tuple)) or len(row) != 2:
                            raise TypeError(
                                "P3 objective %d is not a value/direction pair" %
                                objective_index)
                        value, minimize = row
                        if isinstance(value, bool):
                            raise TypeError("P3 objective %d is bool" % objective_index)
                        value = float(value)
                        if not math.isfinite(value):
                            raise ValueError(
                                "non-finite P3 objective %d" % objective_index)
                        if type(minimize) is not bool:
                            raise TypeError(
                                "P3 objective %d direction is not bool" %
                                objective_index)
                        objectives.append([value, minimize])
                    res["feasibility"] = feasibility
                    res["feasible"] = feasible
                    res["objectives"] = objectives
                except BaseException as exc:  # noqa: BLE001 — drop just this boundary
                    results[tid] = {"ok": False, "error":
                                    ("aggregate: %s: %s" % (type(exc).__name__, exc))[:500]}
                    continue
                res.pop("metrics_json", None)  # bulky; not needed upstream
                kept_metrics.append(metrics)
            out["p3_evaluated_count"] = len(kept_metrics)
            out["p3_feasible_count"] = sum(
                1 for tid in p3_ids
                if (results.get(tid) or {}).get("ok")
                and (results.get(tid) or {}).get("feasible") is True)
            if kept_metrics:
                hypervolume = float(problem._score(kept_metrics))
                if not math.isfinite(hypervolume) or hypervolume < 0.0:
                    raise ValueError("invalid P3 hypervolume: %r" % hypervolume)
                out["p3_hypervolume"] = hypervolume
        except BaseException as exc:  # noqa: BLE001 — grader-side failure: fail closed
            out["driver_error"] = ("%s: %s" % (type(exc).__name__, exc))[:500]

    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, allow_nan=False)
    os.replace(tmp, out_path)


if __name__ == "__main__":
    main()
