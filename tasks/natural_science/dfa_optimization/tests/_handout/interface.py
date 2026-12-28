#!/usr/bin/env python3
"""FIXED. The single evaluation entrypoint. Read it; do not edit it.

Everything that turns `metagga_functional.py` into a number goes through this
file -- your own local runs, the mid-run feedback probe, and the final grading.
One code path, so the numbers you see and the numbers you are scored on are
produced by the same machinery. The grader restores the original before it runs
anything, so edits here change nothing except your own local results.

    python interface.py selfeval                 # the labelled data in /app/data
    python interface.py selfeval --limit 8       # a quick subset while iterating
    python interface.py probe                    # kernel sanity checks only, seconds
    python interface.py evaluate --data DIR --out FILE

`selfeval` is unlimited and is where the work belongs. It runs the SAME frozen
protocol (dft_protocol.py) over the labelled entries you were given and reports
mean absolute error per data type, in kcal/mol, alongside the convergence
diagnostics. It does not report a score: the scale the score is expressed on is
defined by reference calculations you do not have.

A note on cost. Each entry is a linear combination of all-electron single points
at quadruple-zeta quality; a full pass over the labelled set is not instant, and
the graded set is larger. `--limit` exists so that fixing a broken kernel does
not cost a full pass. `probe` costs seconds and catches most mistakes before any
SCF starts -- run it first, every time.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import dft_protocol as proto  # noqa: E402

HARTREE_TO_KCAL = proto.HARTREE_TO_KCAL
DATA_TYPES = ("BH", "IS", "NC", "TC", "TM")


# ===========================================================================
# Loading the submission
# ===========================================================================

def load_functional(app_dir: Path):
    """Import `metagga_functional.py` from `app_dir` and check its surface.

    Returns (kernel, d4_params, meta). Raises RuntimeError with a message that
    says exactly what is wrong -- this is the first thing that runs, and a bad
    import here is by far the most common way to score zero.
    """
    path = app_dir / "metagga_functional.py"
    if not path.is_file():
        raise RuntimeError(f"submission not found: {path}")
    src = path.read_bytes()
    # The submission may import helper .py files sitting next to it. The grader runs
    # the RESTORED interface from outside /app, so the submission's own directory is
    # not on sys.path by default -- without this, a sidecar import succeeds in the
    # agent's local run and fails at grading time.
    app_str = str(app_dir.resolve())
    if app_str not in sys.path:
        sys.path.insert(0, app_str)
    spec = importlib.util.spec_from_file_location("task_candidate_functional", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["task_candidate_functional"] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"metagga_functional.py failed to import: "
                           f"{type(exc).__name__}: {exc}") from exc

    kernel = getattr(mod, "exchange_correlation", None)
    if not callable(kernel):
        raise RuntimeError("metagga_functional.py defines no callable "
                           "`exchange_correlation`")

    d4 = None
    getter = getattr(mod, "get_d4_parameters", None)
    if callable(getter):
        try:
            d4 = getter()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"get_d4_parameters() raised "
                               f"{type(exc).__name__}: {exc}") from exc
        if d4 is not None:
            if not isinstance(d4, dict):
                raise RuntimeError("get_d4_parameters() must return a dict or None")
            allowed = {"s6", "s8", "s9", "a1", "a2", "alp"}
            unknown = set(d4) - allowed
            if unknown:
                raise RuntimeError(f"get_d4_parameters() returned unknown keys "
                                   f"{sorted(unknown)}; allowed: {sorted(allowed)}")
            try:
                d4 = {k: float(v) for k, v in d4.items()}
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"get_d4_parameters() values must be numbers: "
                                   f"{exc}") from exc
            if not all(math.isfinite(v) for v in d4.values()):
                raise RuntimeError("get_d4_parameters() returned a non-finite value")

    meta = {"sha256": hashlib.sha256(src).hexdigest(),
            "bytes": len(src), "uses_dispersion": d4 is not None}
    return kernel, d4, meta


# ===========================================================================
# Kernel probes -- seconds, no SCF, run before anything expensive
# ===========================================================================

# A synthetic grid spanning what a real molecular quadrature actually sees:
# core densities of order 1e3, valence of order 1e-1, and a vacuum tail that
# reaches the numerical floor. Reduced gradients and kinetic densities are
# scaled off the density so the sample stays physical.
def _probe_grid(xp):
    e = xp.linspace(-28.0, 3.5, 96)
    n = 10.0 ** e
    ratios_s = xp.asarray([1e-6, 1e-2, 0.5, 2.0, 8.0])
    out = []
    for rs in ratios_s:
        for rt in (0.05, 0.6, 1.0, 3.0):
            # sigma ~ (reduced gradient)^2 * n^(8/3); tau ~ ratio * Weizsaecker
            sigma = (float(rs) ** 2) * n ** (8.0 / 3.0)
            tau_w = sigma / (8.0 * xp.maximum(n, 1e-300))
            out.append((n, sigma, float(rt) * tau_w + 1e-30))
    n = xp.concatenate([o[0] for o in out])
    sigma = xp.concatenate([o[1] for o in out])
    tau = xp.concatenate([o[2] for o in out])
    return n, sigma, tau


def _derivative_probe_grid(xp):
    """The subset of that grid on which a numerical derivative means anything.

    The finiteness check above needs the extremes; the derivative check cannot
    survive them, and the failure is a FALSE POSITIVE that costs a correct
    submission 20%. Three separate reasons, each measured:

      * `sigma_ab` is a dot product of two real vectors whose lengths are fixed
        by `sigma_aa` and `sigma_bb`, so `|sigma_ab| <= sqrt(sigma_aa sigma_bb)`
        always. Sampling with all three equal sits exactly ON that surface, and
        since the check perturbs them independently, half its steps land where no
        density can go. Held at 0.8 of the bound instead, which also exercises
        the mixed channel instead of zeroing it.
      * `tau_s >= sigma_ss / (8 n_s)` is the von Weizsaecker bound, saturated
        only in a one-orbital region. Below it every library meta-GGA regularises
        its iso-orbital variable, so the derivatives it reports describe one
        branch while its energy follows another. Ratios stay above 1.5.
      * In the far vacuum and at vanishing reduced gradient the tau and sigma
        contributions to `n * exc` fall below the roundoff of the difference
        quotient itself: the numerator evaluates to exactly zero while a
        perfectly correct analytic derivative is finite. Measured on r2SCAN at
        n = 4e-13, reduced gradient 1e-6: numerical 0.0, analytic 4.3e-24.

    Together these made the SAME functional pass hand-written and fail wrapped
    from the library -- r2SCAN, the second-rung reference itself, scored 1.99.
    On this grid the wrapped references land at 2.7e-6 and 2.3e-4, while a
    potential wrong by 10% in any one channel still fails, and a wrong SIGN
    fails at ~2.0. The check got sharper, not looser: it now resolves the tau
    channel, which the vacuum tail had been drowning.
    """
    e = xp.linspace(-2.0, 3.5, 96)
    n = 10.0 ** e
    ratios_s = xp.asarray([0.1, 0.5, 2.0, 8.0])
    out = []
    for rs in ratios_s:
        for rt in (1.5, 3.0, 10.0):
            sigma = (float(rs) ** 2) * n ** (8.0 / 3.0)
            tau_w = sigma / (8.0 * xp.maximum(n, 1e-300))
            out.append((n, sigma, float(rt) * tau_w))
    n = xp.concatenate([o[0] for o in out])
    sigma = xp.concatenate([o[1] for o in out])
    tau = xp.concatenate([o[2] for o in out])
    return n, sigma, tau


def _spin_probe_inputs(n, sigma, tau, xp, *, correlation):
    """Exercise balanced and unequal spin populations with physical gradients."""
    fraction = xp.repeat(xp.asarray([0.5, 0.2, 0.8]), n.size)
    other = 1.0 - fraction
    n, sigma, tau = (xp.tile(value, 3) for value in (n, sigma, tau))
    return (
        xp.stack([fraction * n, other * n], axis=-1),
        xp.stack([fraction**2 * sigma, correlation * fraction * other * sigma,
                  other**2 * sigma], axis=-1),
        xp.stack([fraction * tau, other * tau], axis=-1),
    )


def scoring_array_module():
    """The array module the SCF will hand the kernel.

    The kernel receives `xp`, so probing on the host module while grading on the
    device one would leave a gap exactly the size of `if xp.__name__ == "numpy"`.
    Both the graded path and the agent's own `probe` command resolve it here, so
    the two cannot disagree about what was exercised.
    """
    try:
        import cupy
        cupy.zeros(1)          # present-but-unusable must not win
        return cupy
    except Exception:  # noqa: BLE001
        return None


def probe_kernel(kernel, xp=None) -> dict:
    """Shape, finiteness and derivative-consistency checks on a synthetic grid.

    Three things are measured, all of them cheap and all of them things that
    otherwise surface only as an unconvergeable SCF hours later:

    `finite`    -- exc and all three potentials are finite everywhere on a grid
                   spanning ~30 orders of magnitude in density.
    `consistent`-- vrho, vsigma and vtau agree with the numerical derivatives of
                   n * exc. An inconsistent set means the SCF minimises a
                   different functional than the one being scored; the grader
                   rejects the submission when this fails.
    `semilocal_channels` -- which of the three inputs the kernel actually
                   responds to. Informational: a functional that ignores sigma
                   and tau is a local-density approximation, which is where the
                   starter already sits.
    """
    if xp is None:
        import numpy as xp  # noqa: N813
    n, sigma, tau = _probe_grid(xp)
    rho2, sig3, tau2 = _spin_probe_inputs(n, sigma, tau, xp, correlation=1.0)
    ng = int(rho2.shape[0])

    out = {"grid_points": ng, "finite": 0, "consistent": 0, "error": "",
           "max_rel_deviation": None, "semilocal_channels": [],
           "array_module": getattr(xp, "__name__", "unknown")}

    def call(r, s, t):
        res = kernel(r, s, t, spin_polarized=True, xp=xp)
        if not isinstance(res, (tuple, list)) or len(res) != 4:
            raise ValueError("kernel must return (exc, vrho, vsigma, vtau)")
        arrays = [xp.asarray(x, dtype=xp.float64) for x in res]
        count = r.shape[0]
        shapes = ((count,), (count, 2), (count, 3), (count, 2))
        for name, arr, shape in zip(("exc", "vrho", "vsigma", "vtau"), arrays, shapes):
            if tuple(arr.shape) != shape:
                raise ValueError(f"{name} has shape {tuple(arr.shape)}, expected {shape}")
            if not bool(xp.all(xp.isfinite(arr))):
                raise ValueError(f"kernel returned non-finite {name} on the probe grid")
        return arrays

    try:
        exc, vrho, vsigma, vtau = call(rho2, sig3, tau2)
    except Exception as exc_:  # noqa: BLE001
        out["error"] = f"{type(exc_).__name__}: {exc_}"[:300]
        return out

    out["finite"] = 1

    # Switch to the well-conditioned physical subset for the derivative audit.
    # Finiteness wants the extremes; a difference quotient cannot survive them.
    n, sigma, tau = _derivative_probe_grid(xp)
    rho2, sig3, tau2 = _spin_probe_inputs(n, sigma, tau, xp, correlation=0.8)
    n = xp.sum(rho2, axis=-1)
    ng = int(n.shape[0])
    try:
        exc, vrho, vsigma, vtau = call(rho2, sig3, tau2)
    except Exception as exc_:  # noqa: BLE001
        out["finite"] = 0
        out["error"] = f"derivative probe failed: {type(exc_).__name__}: {exc_}"[:300]
        return out

    # --- derivative consistency, as a DIRECTIONAL derivative -----------------
    #
    # The obvious test -- difference each input channel on its own and compare to
    # the matching potential -- does not work here, and the failure is not subtle:
    # a reference library's own gradient-corrected functional scores WORSE on it
    # than a hand-written one. Two reasons, both about conditioning rather than
    # correctness.
    #
    #   * A step with an absolute floor drives sigma NEGATIVE wherever sigma is
    #     smaller than the floor, so the difference straddles zero and evaluates
    #     the kernel at unphysical inputs.
    #   * Even with a purely relative step, sigma's contribution to n*exc can be
    #     ~1e-21 of the total at low reduced gradient. The two perturbed energies
    #     are then bit-identical, the difference quotient is exactly 0, and the
    #     (perfectly correct) analytic value reads as 100% wrong.
    #
    # So perturb every channel AT ONCE along a fixed pseudo-random direction,
    # multiplicatively -- x -> x * (1 + h*d) with d in {-1,+1}. The step never
    # crosses zero, it is scaled to each value, and the energy moves by O(h*f)
    # instead of by O(h * something negligible). The analytic counterpart is the
    # directional derivative sum_c v_c * d_c * x_c. Several directions are used so
    # a single channel's error cannot hide behind the others' contributions.
    def energy_density(r, s, t):
        e, _, _, _ = call(r, s, t)
        return (r[:, 0] + r[:, 1]) * e

    def direction(seed, ng):
        # Deterministic +/-1 pattern, no RNG dependency: the grader must get the
        # same verdict as the agent's own local run.
        idx = xp.arange(ng)
        return [1.0 - 2.0 * (((idx * (2 * k + 3) + seed * 7 + k) // 3) % 2)
                for k in range(7)]

    H = 1.0e-4
    meaningful = n > 1e-16
    worst = 0.0
    responds = set()
    try:
        for name, ana in (("rho", vrho), ("sigma", vsigma), ("tau", vtau)):
            if bool(xp.any(xp.abs(ana) > 1e-14)):
                responds.add(name)
        for seed in range(4):
            d = direction(seed, ng)
            dr = xp.stack(d[0:2], axis=-1)
            ds = xp.stack(d[2:5], axis=-1)
            dt = xp.stack(d[5:7], axis=-1)
            f_p = energy_density(rho2 * (1.0 + H * dr), sig3 * (1.0 + H * ds),
                                 tau2 * (1.0 + H * dt))
            f_m = energy_density(rho2 * (1.0 - H * dr), sig3 * (1.0 - H * ds),
                                 tau2 * (1.0 - H * dt))
            num = (f_p - f_m) / (2.0 * H)
            ana = (xp.sum(vrho * dr * rho2, axis=-1)
                   + xp.sum(vsigma * ds * sig3, axis=-1)
                   + xp.sum(vtau * dt * tau2, axis=-1))
            # A central difference cannot resolve a directional derivative below
            # the roundoff of its own numerator.
            floor = 2.3e-16 * xp.maximum(xp.abs(f_p), xp.abs(f_m)) / H
            scale = xp.maximum(xp.maximum(xp.abs(num), xp.abs(ana)), floor)
            mask = meaningful & (scale > 0)
            if bool(xp.any(mask)):
                rel = xp.abs(num - ana)[mask] / scale[mask]
                worst = max(worst, float(xp.max(rel)))
    except Exception as exc_:  # noqa: BLE001
        out["finite"] = 0
        out["error"] = f"derivative probe failed: {type(exc_).__name__}: {exc_}"[:300]
        return out

    out["max_rel_deviation"] = worst
    # 5e-2 catches GROSS inconsistency, not small ones, and that is deliberate.
    # Measured on this grid at H = 1e-4: an exact local-density implementation lands
    # at 4e-10, an exact gradient-corrected one at 2.4e-3 (its energy has far more
    # curvature, so the central difference's own truncation error is larger), and a
    # potential wrong by 10% in one channel lands at 9.1e-2. A 1% error lands at
    # 9.9e-3 and is NOT caught -- below that level the check cannot separate a real
    # inconsistency from its own differencing error, and a threshold tight enough to
    # try would fail correct submissions. The gate exists to catch derivatives that
    # are simply wrong, which is what makes an SCF converge a functional nobody
    # designed; it is not a precision audit.
    out["consistent"] = int(worst < 5.0e-2)
    out["semilocal_channels"] = sorted(responds)
    return out


# ===========================================================================
# Data pool
# ===========================================================================

def _read_xyz(path: Path) -> str:
    lines = path.read_text().splitlines()
    return "\n".join(ln.strip() for ln in lines[2:] if ln.strip())


def load_pool(data_dir: Path):
    """Read a pool laid out as molecules.csv + molecules/*.xyz + entries.csv."""
    data_dir = Path(data_dir)
    molecules = {}
    for row in csv.DictReader((data_dir / "molecules.csv").open()):
        molecules[row["molecule_id"]] = proto.Molecule(
            mol_id=row["molecule_id"],
            geometry=_read_xyz(data_dir / row["geometry_file"]),
            charge=int(row["charge"]),
            multiplicity=int(row["multiplicity_2S_plus_1"]),
            basis=row["basis"],
        )
    entries = []
    for row in csv.DictReader((data_dir / "entries.csv").open()):
        terms = []
        for tok in row["energy_expression"].split(";"):
            coef, _, mol = tok.strip().partition("* E(")
            terms.append((float(coef), mol.rstrip(")")))
        entries.append({
            "entry_id": row["entry_id"],
            "subset": row.get("subset", ""),
            "data_type": row["data_type"],
            "terms": terms,
            "reference_kcal": float(row["reference_energy_hartree"]) * HARTREE_TO_KCAL,
        })
    missing = {m for e in entries for _, m in e["terms"]} - set(molecules)
    if missing:
        raise RuntimeError(f"entries reference unknown structures: {sorted(missing)[:5]}")
    return molecules, entries


def required_molecules(entries) -> list:
    """Distinct structures the entries need, in first-appearance order."""
    out, seen = [], set()
    for e in entries:
        for _, mid in e["terms"]:
            if mid not in seen:
                seen.add(mid)
                out.append(mid)
    return out


# ===========================================================================
# Evaluation
# ===========================================================================

def evaluate(app_dir: Path, data_dir: Path, *, limit: int = 0,
             max_wall_sec: float | None = None,
             per_point_wall_sec: float | None = None,
             progress=None) -> dict:
    """Run the frozen protocol over a pool and compose the entry errors.

    Returns raw measurements only. No score is computed here: mapping errors
    onto a scale needs the reference levels, which live grader-side.
    """
    t_start = time.monotonic()
    result = {
        "ok": False, "error": "", "data_dir": str(data_dir),
        "single_points": [], "entries": [], "probe": {},
        "wall_sec": 0.0, "timed_out": 0,
    }
    try:
        kernel, d4_params, meta = load_functional(app_dir)
    except RuntimeError as exc:
        result["error"] = str(exc)
        return result
    result["functional"] = meta

    result["probe"] = probe_kernel(kernel, xp=scoring_array_module())
    if not result["probe"].get("finite"):
        result["error"] = "kernel probe failed: " + (result["probe"].get("error")
                                                     or "non-finite output")
        return result
    if not result["probe"].get("consistent"):
        result["error"] = "kernel potentials do not match the energy derivatives"
        return result

    molecules, entries = load_pool(data_dir)
    if limit:
        entries = entries[:limit]
    needed = required_molecules(entries)

    energies = {}
    for i, mid in enumerate(needed, 1):
        remaining = None
        if max_wall_sec:
            remaining = max_wall_sec - (time.monotonic() - t_start)
            if remaining <= 0:
                result["timed_out"] = 1
                break
        cap = per_point_wall_sec
        if remaining is not None:
            cap = remaining if cap is None else min(cap, remaining)
        sp = proto.run_single_point(
            molecules[mid], kernel=kernel,
            # Any base damping set would do -- see d4_energy: the candidate's own
            # parameters (plus explicit defaults) replace all six.
            disp="PBE" if d4_params is not None else None,
            d4_params=d4_params, max_wall_sec=cap)
        energies[mid] = sp.energy
        result["single_points"].append({
            "molecule_id": mid, "energy": sp.energy, "converged": int(sp.converged),
            "attempts": sp.attempts, "guess": sp.guess, "strategy": sp.strategy,
            "n_solutions": sp.n_solutions, "spread_kcal": round(sp.spread_kcal, 6),
            "s_squared": sp.s_squared, "d_population": sp.d_population,
            "d4_ok": int(sp.d4_ok), "nbas": sp.nbas,
            "wall_sec": round(sp.wall_sec, 3), "timed_out": int(sp.timed_out),
            "error": sp.error,
        })
        if progress:
            progress(i, len(needed), mid, sp)
        elif i % 25 == 0 or i == len(needed):
            done = sum(1 for r in result["single_points"] if r["converged"])
            print(f"[eval] {i}/{len(needed)} single points  "
                  f"({i - done} failed)  {time.monotonic() - t_start:.0f}s elapsed",
                  file=sys.stderr, flush=True)

    for e in entries:
        vals = [energies.get(mid) for _, mid in e["terms"]]
        failed = any(v is None for v in vals)
        row = {"entry_id": e["entry_id"], "subset": e["subset"],
               "data_type": e["data_type"],
               "reference_kcal": e["reference_kcal"],
               "predicted_kcal": None, "abs_error_kcal": None,
               "failed": int(failed),
               "missing": [mid for (_, mid), v in zip(e["terms"], vals) if v is None]}
        if not failed:
            pred = sum(c * energies[mid] for c, mid in e["terms"]) * HARTREE_TO_KCAL
            if math.isfinite(pred):
                row["predicted_kcal"] = pred
                row["abs_error_kcal"] = abs(pred - e["reference_kcal"])
            else:
                row["failed"] = 1
        result["entries"].append(row)

    result["wall_sec"] = round(time.monotonic() - t_start, 2)
    result["ok"] = True
    return result


def mae_by(entries, key: str) -> dict:
    """Mean absolute error grouped by `data_type` or `subset`, converged only."""
    buckets = {}
    for e in entries:
        if e["abs_error_kcal"] is None:
            continue
        buckets.setdefault(e[key], []).append(e["abs_error_kcal"])
    return {k: sum(v) / len(v) for k, v in buckets.items() if v}


# ===========================================================================
# CLI
# ===========================================================================

def _report(res: dict) -> None:
    if not res["ok"]:
        print(f"FAILED: {res['error']}", file=sys.stderr)
        return
    p = res["probe"]
    dev = p.get("max_rel_deviation")
    dev_txt = "n/a" if dev is None else f"{dev:.2e}"
    print(f"\nkernel probe: finite={bool(p['finite'])} "
          f"derivatives_consistent={bool(p['consistent'])} "
          f"max_rel_deviation={dev_txt}")
    print(f"              responds to: {', '.join(p['semilocal_channels']) or 'nothing'}")

    sp = res["single_points"]
    bad = [s for s in sp if not s["converged"]]
    print(f"\nsingle points: {len(sp)}  converged {len(sp) - len(bad)}  "
          f"failed {len(bad)}   wall {res['wall_sec']:.0f}s")
    for s in bad[:10]:
        print(f"  FAILED {s['molecule_id']}: {s['error'][:90]}")

    ents = res["entries"]
    failed = [e for e in ents if e["failed"]]
    print(f"\nentries: {len(ents)}  scored {len(ents) - len(failed)}  "
          f"unusable {len(failed)}")
    per_type = mae_by(ents, "data_type")
    print(f"\n{'data type':<12} {'N':>4} {'MAE kcal/mol':>14}")
    counts = {}
    for e in ents:
        counts[e["data_type"]] = counts.get(e["data_type"], 0) + 1
    for k in DATA_TYPES:
        if k in per_type:
            print(f"{k:<12} {counts[k]:>4} {per_type[k]:>14.4f}")
    scored = [e["abs_error_kcal"] for e in ents if e["abs_error_kcal"] is not None]
    if scored:
        print(f"{'ALL':<12} {len(scored):>4} {sum(scored) / len(scored):>14.4f}")
    if failed:
        print(f"\n{len(failed)} entries could not be evaluated. Each is scored far "
              f"worse than any answer you could have computed -- fix them first.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)

    sp = sub.add_parser("selfeval", help="run the labelled data in /app/data")
    sp.add_argument("--data", type=Path, default=Path(os.environ.get("DATA_DIR", "/app/data")))
    sp.add_argument("--limit", type=int, default=0)
    sp.add_argument("--out", type=Path, default=None)
    sp.add_argument("--app-dir", type=Path, default=Path(os.environ.get("APP_DIR", "/app")))

    ev = sub.add_parser("evaluate", help="run a pool and write raw measurements")
    ev.add_argument("--data", type=Path, required=True)
    ev.add_argument("--out", type=Path, required=True)
    ev.add_argument("--limit", type=int, default=0)
    ev.add_argument("--app-dir", type=Path, default=Path(os.environ.get("APP_DIR", "/app")))
    ev.add_argument("--max-wall-sec", type=float, default=None)
    ev.add_argument("--per-point-wall-sec", type=float, default=None)

    pr = sub.add_parser("probe", help="kernel sanity checks only (seconds)")
    pr.add_argument("--app-dir", type=Path, default=Path(os.environ.get("APP_DIR", "/app")))

    args = ap.parse_args()

    if args.mode == "probe":
        try:
            kernel, d4, meta = load_functional(args.app_dir)
        except RuntimeError as exc:
            print(f"FAILED: {exc}", file=sys.stderr)
            return 1
        res = probe_kernel(kernel, xp=scoring_array_module())
        print(json.dumps({"functional": meta, "d4_parameters": d4, "probe": res},
                         indent=2))
        return 0 if res.get("finite") and res.get("consistent") else 1

    def progress(i, total, mid, point):
        flag = "ok " if point.converged else "FAIL"
        print(f"[{i:>4}/{total}] {flag} {mid:<34} "
              f"{point.wall_sec:6.1f}s  n_sol={point.n_solutions}", flush=True)

    res = evaluate(args.app_dir, args.data, limit=args.limit,
                   max_wall_sec=getattr(args, "max_wall_sec", None),
                   per_point_wall_sec=getattr(args, "per_point_wall_sec", None),
                   progress=progress if args.mode == "selfeval" else None)

    if getattr(args, "out", None):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res))
    if args.mode == "selfeval":
        _report(res)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
