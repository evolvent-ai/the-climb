#!/usr/bin/env python3
"""Re-derive the K = 50 / q95 clear contract from committed artifacts.


The design record (``solution/reference.md`` section 15)
requires that the numbers in ``tests/ladder/spec.json`` and the rung metas be
reproducible from frozen inputs by a committed script rather than quoted. This
is that script. It does two independent things:

1. **Analytic.** From the signed ``(mean, sd, n_seeds)`` of every rung it
   derives the q95 clear targets ``mean + z95 * sd * sqrt(1/K + 1/N)``, the tie
   floor, the normal-model adjacent false clear against those targets, and the
   smallest K that meets the predeclared error contract -- 95% self-clear, at
   most 1% adjacent false clear -- together with the gap that contract
   requires at the spec's K.

2. **Empirical.** It bootstraps the whole procedure, signing and scoring, from
   the per-label signing vectors in ``tests/ladder/signing_scores.json``, the
   values every signed mean and sd was computed from. Each resample draws N
   labels to form a signed mean, sd and target, and K labels to form a scoring
   mean. Self-clear is P(scoring mean <= target); the adjacent false clear is
   P(the weak rung's K-mean <= the strong rung's resampled target).
   ``--cohort`` runs the same bootstrap on another file of that format, for
   example an extracted historical cohort. ``solution/reference.md``
   gives the immutable archive path and extraction command.

Nothing here re-signs anything or moves a target. It reports.

Usage:
    python3 tests/ladder/calibrate.py                     # analytic + bootstrap
    python3 tests/ladder/calibrate.py --resamples 200000
    python3 tests/ladder/calibrate.py --json report.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_TASK = _HERE.parent.parent

# Predeclared error contract. z99 is the one-sided 99% normal quantile: the
# adjacent weaker rung may clear at most 1% of the time.
Z95 = 1.6448536269514722
Z99 = 2.3263478740408408
MAX_ADJACENT_FALSE_CLEAR = 0.01
SELF_CLEAR_BAND = (0.94, 0.96)
# 1,000,000 resamples take about 4 s per rung on one core; draws are chunked.
DEFAULT_RESAMPLES = 1_000_000
CHUNK = 10_000
BOOTSTRAP_SEED = 20260812
SIGNING_SCORES = _HERE / "signing_scores.json"
TAGS = ("L1", "L2", "L3")


import sys
sys.path.insert(0, "/opt/task_infra")
try:
    from metadata import load_metadata, validate_metadata, write_metadata
except ModuleNotFoundError:
    from climb_bench.metadata import load_metadata, validate_metadata, write_metadata


def _load_contract():
    path = _HERE / "contract.py"
    spec = importlib.util.spec_from_file_location("task_ladder_contract_cal", path)
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:  # pragma: no cover - importlib contract
        raise ImportError(f"could not load ladder contract from {path}")
    spec.loader.exec_module(module)
    return module


contract = _load_contract()


def signed_rungs(tests_dir=None):
    """(value, sd, n_seeds) per signed reward-bearing rung, from the metas."""
    import yaml

    tests_dir = Path(tests_dir) if tests_dir is not None else _HERE.parent
    out = {}
    for tag in TAGS:
        meta = load_metadata(tests_dir / "ladder" / tag.lower() / "meta.yaml")
        score = {**meta["score"], **meta["attributes"]}
        if not score["eligible"] or score["value"] is None:  # unsigned
            continue
        measured = score["measured"]
        out[tag] = (float(score["value"]), float(measured["sd"]),
                    int(measured["n_seeds"]))
    return out


def spec_single_panel_sd(tests_dir=None):
    """The measured single-panel sd the tie floor is derived from."""
    tests_dir = Path(tests_dir) if tests_dir is not None else _HERE.parent
    spec = json.loads((tests_dir / "ladder" / "spec.json").read_text())
    value = spec.get("single_panel_sd")
    return None if value is None else float(value)


def required_gap(sd_weak, sd_strong, n_strong, score_labels):
    """Smallest mean gap with <= 1% adjacent false clear at K panels.

    The strong rung's target is ``mu_s + Z95*sd_s*sqrt(1/K + 1/N_s)``; the weak
    rung's K-mean has sd ``sd_w/sqrt(K)``. ``P(mean_K(weak) <= target) <= 1%``
    holds when ``mu_w - mu_s >= Z95*sd_s*sqrt(1/K + 1/N_s) + Z99*sd_w/sqrt(K)``.
    """
    k = int(score_labels)
    return (Z95 * float(sd_strong) * math.sqrt(1.0 / k + 1.0 / int(n_strong))
            + Z99 * float(sd_weak) / math.sqrt(k))


def minimum_labels(mu_weak, sd_weak, mu_strong, sd_strong, n_strong):
    """Smallest integer K whose required gap the signed gap meets, else None.

    The required gap falls with K towards ``Z95*sd_s/sqrt(N_s)``, the part
    that comes from the strong rung's own signing sample; a gap at or below
    that floor is not enough at any K.
    """
    gap = float(mu_weak) - float(mu_strong)
    if gap <= 0.0:
        raise ValueError("the weaker rung must have a strictly larger mean")

    def enough(k):
        return required_gap(sd_weak, sd_strong, n_strong, k) <= gap

    if gap <= Z95 * float(sd_strong) / math.sqrt(int(n_strong)):
        return None
    hi = 1
    while not enough(hi):
        hi *= 2
        if hi > 1 << 40:  # pragma: no cover - guarded by the floor check
            return None
    lo = hi // 2 + 1 if hi > 1 else 1
    while lo < hi:
        mid = (lo + hi) // 2
        if enough(mid):
            hi = mid
        else:
            lo = mid + 1
    return hi


def normal_false_clear(mu_weak, sd_weak, target_strong, score_labels):
    """P(mean of K weak-rung panels <= the strong rung's target), normal model."""
    se = float(sd_weak) / math.sqrt(int(score_labels))
    return statistics.NormalDist(float(mu_weak), se).cdf(float(target_strong))


def procedure_false_clear(mu_weak, sd_weak, mu_strong, sd_strong, n_strong,
                          score_labels):
    """The same probability over signing and scoring together, normal model.

    The strong rung's signed mean is itself an N-label draw; its sd is taken
    as known.
    """
    k, n = int(score_labels), int(n_strong)
    centre = (float(mu_strong) - float(mu_weak)
              + Z95 * float(sd_strong) * math.sqrt(1.0 / k + 1.0 / n))
    spread = math.sqrt(float(sd_weak) ** 2 / k + float(sd_strong) ** 2 / n)
    return statistics.NormalDist().cdf(centre / spread)


def _wilson_upper(hits, n, z=Z95):
    """One-sided upper confidence bound on a Monte Carlo proportion."""
    n = int(n)
    p = hits / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / den
    return min(1.0, centre + half)


def _procedure_draws(values, resamples, score_labels, seed):
    """Per resample: a target from N draws and a scoring mean from K draws."""
    import numpy as np

    x = np.asarray(values, dtype=float)
    n, k, resamples = x.size, int(score_labels), int(resamples)
    factor = contract.Q95_Z * math.sqrt(1.0 / k + 1.0 / n)
    rng = np.random.default_rng(seed)
    targets = np.empty(resamples, dtype=float)
    means = np.empty(resamples, dtype=float)
    for start in range(0, resamples, CHUNK):
        take = min(CHUNK, resamples - start)
        signing = x[rng.integers(0, n, size=(take, n))]
        targets[start:start + take] = (signing.mean(axis=1)
                                       + factor * signing.std(axis=1, ddof=1))
        means[start:start + take] = x[
            rng.integers(0, n, size=(take, k))].mean(axis=1)
    return targets, means


def load_cohort(path=SIGNING_SCORES):
    """Per-label score vectors in the formal_scores.json format, or None."""
    path = Path(path)
    if not path.is_file():
        return None
    doc = json.loads(path.read_text())
    return {
        "labels": doc["labels"],
        "scores": {tag.upper(): list(map(float, vec))
                   for tag, vec in doc["scores"].items()},
        "source_digests": doc.get("source_digests", {}),
        "reference_digest": doc.get("reference_digest", ""),
        "env": doc.get("env"),
    }


def report(*, score_labels=50, resamples=DEFAULT_RESAMPLES, tests_dir=None,
           cohort_path=SIGNING_SCORES, single_panel_sd=None):
    rungs = signed_rungs(tests_dir)
    if single_panel_sd is None:
        single_panel_sd = spec_single_panel_sd(tests_dir)
    k = int(score_labels)
    q = contract.CLEAR_QUANTILE
    targets = {tag: contract.clear_target(mu, sd, k, q, n)
               for tag, (mu, sd, n) in rungs.items()}
    pairs = [(w, s) for w, s in (("L1", "L2"), ("L2", "L3"))
             if w in rungs and s in rungs]
    out = {
        "protocol": contract.CLEAR_PROTOCOL,
        "clear_quantile": q,
        "score_labels": k,
        "z95": Z95,
        "z99": Z99,
        "signed": {tag: {"mean": mu, "sd": sd, "n_seeds": n}
                   for tag, (mu, sd, n) in rungs.items()},
        "clear_targets": targets,
        "minimum_labels": {
            f"{w}_{s}": (minimum_labels(*rungs[w][:2], *rungs[s])
                         if rungs[w][0] > rungs[s][0] else None)
            for w, s in pairs},
        "required_gap": {
            f"{w}_{s}": required_gap(rungs[w][1], rungs[s][1], rungs[s][2], k)
            for w, s in pairs},
        "mean_gaps": {f"{w}_{s}": rungs[w][0] - rungs[s][0] for w, s in pairs},
        "target_gaps": {f"{w}_{s}": targets[w] - targets[s] for w, s in pairs},
        "normal_false_clear": {
            f"{w}_over_{s}": normal_false_clear(*rungs[w][:2], targets[s], k)
            for w, s in pairs},
    }
    if "L2" in rungs and "L3" not in rungs:
        # What an L3 must beat L2 by, if its sd and N equal L2's.
        _, sd2, n2 = rungs["L2"]
        out["required_gap"]["L2_L3_if_sd_equal"] = required_gap(sd2, sd2, n2, k)
    if single_panel_sd is not None:
        out["tie_tolerance"] = contract.tie_tolerance(single_panel_sd, k)

    cohort = load_cohort(cohort_path)
    if cohort is None:
        out["bootstrap"] = {"status": "unavailable",
                            "reason": f"{cohort_path} is not present"}
        return out
    try:
        import numpy  # noqa: F401
    except ImportError:  # pragma: no cover - numpy is a task dependency
        out["bootstrap"] = {"status": "unavailable", "reason": "numpy missing"}
        return out

    tags = [tag for tag in TAGS if tag in cohort["scores"]]
    boot = {"status": "ok", "resamples": int(resamples), "seed": BOOTSTRAP_SEED,
            "cohort": {"n": len(cohort["labels"]),
                       "first": cohort["labels"][0],
                       "last": cohort["labels"][-1],
                       "env": cohort["env"]},
            "source_digests": cohort["source_digests"],
            "reference_digest": cohort["reference_digest"],
            "self_clear": {}, "false_clear": {}}
    draws, stats = {}, {}
    for index, tag in enumerate(TAGS):
        if tag not in tags:
            continue
        vec = cohort["scores"][tag]
        draws[tag] = _procedure_draws(vec, resamples, k, BOOTSTRAP_SEED + index)
        stats[tag] = (statistics.fmean(vec), statistics.stdev(vec), len(vec))
        targets_b, means_b = draws[tag]
        hits = int((means_b <= targets_b).sum())
        p = hits / int(resamples)
        boot["self_clear"][tag] = {
            "self_clear": p,
            "mc_sd": math.sqrt(p * (1.0 - p) / int(resamples)),
            "cohort_mean": stats[tag][0],
            "cohort_sd": stats[tag][1],
            "n": stats[tag][2],
        }
    for weak, strong in (("L1", "L2"), ("L2", "L3")):
        if weak not in draws or strong not in draws:
            continue
        hits = int((draws[weak][1] <= draws[strong][0]).sum())
        (mw, sw, _), (ms, ss, ns) = stats[weak], stats[strong]
        boot["false_clear"][f"{weak}_over_{strong}"] = {
            "false_clear": hits / int(resamples),
            "mc_upper_95": _wilson_upper(hits, resamples),
            "normal_procedure": procedure_false_clear(mw, sw, ms, ss, ns, k),
        }
    out["bootstrap"] = boot
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--score-labels", type=int, default=50)
    ap.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    ap.add_argument("--single-panel-sd", type=float, default=None)
    ap.add_argument("--cohort", type=Path, default=SIGNING_SCORES,
                    help="per-label score vectors (default: the signing vectors)")
    ap.add_argument("--json", default=None, help="also write the full report here")
    args = ap.parse_args()

    doc = report(score_labels=args.score_labels, resamples=args.resamples,
                 single_panel_sd=args.single_panel_sd, cohort_path=args.cohort)

    print(f"protocol           {doc['protocol']}")
    print(f"score_labels       {doc['score_labels']}   "
          f"clear_quantile {doc['clear_quantile']}")
    print("\nrung        signed mean        single-panel sd    N     q95 target")
    for tag, s in doc["signed"].items():
        print(f"{tag:<11} {s['mean']:.12f}     {s['sd']:.8f}         "
              f"{s['n_seeds']:<5} {doc['clear_targets'][tag]:.12f}")
    if "tie_tolerance" in doc:
        print(f"\ntie_tolerance      {doc['tie_tolerance']:.15f}")
    for key, gap in doc["target_gaps"].items():
        print(f"target gap {key:<7} {gap:.15f}")
    for key, need in doc["required_gap"].items():
        have = doc["mean_gaps"].get(key)
        kmin = doc["minimum_labels"].get(key)
        print(f"required gap {key:<18} {need:.4e} at K = {doc['score_labels']}"
              + ("" if have is None else
                 f"; signed gap {have:.4e}; minimum K {kmin}"))
    print("\nnormal-model adjacent false clear against the signed targets")
    for key, value in doc["normal_false_clear"].items():
        flag = "OK " if value <= MAX_ADJACENT_FALSE_CLEAR else "OVER"
        print(f"  {flag} {key:<12} {value:.6%}")

    boot = doc["bootstrap"]
    if boot.get("status") != "ok":
        print(f"\nbootstrap unavailable: {boot.get('reason')}")
    else:
        print(f"\nbootstrap of the procedure: {boot['resamples']} resamples, "
              f"seed {boot['seed']}, cohort {boot['cohort']['first']}.."
              f"{boot['cohort']['last']} (N = {boot['cohort']['n']}), "
              f"K = {doc['score_labels']}")
        lo, hi = SELF_CLEAR_BAND
        for tag, row in boot["self_clear"].items():
            flag = "OK " if lo <= row["self_clear"] <= hi else "OUT"
            print(f"  {flag} self-clear  {tag}  {row['self_clear']:.4%}"
                  f"   (MC sd {row['mc_sd']:.4%})   cohort mean "
                  f"{row['cohort_mean']:.10f} sd {row['cohort_sd']:.8f}")
        for key, row in boot["false_clear"].items():
            flag = "OK " if row["mc_upper_95"] <= MAX_ADJACENT_FALSE_CLEAR else "OVER"
            print(f"  {flag} false-clear {key}  {row['false_clear']:.4%}"
                  f"   mc95_upper {row['mc_upper_95']:.4%}"
                  f"   normal model {row['normal_procedure']:.4%}")

    if args.json:
        Path(args.json).write_text(json.dumps(doc, indent=2, sort_keys=True))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
