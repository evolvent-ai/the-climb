"""FIXED executable entry point for cnf_phase_space.

Three grader-invoked phases:

    python interface.py train    --config <config.yaml>
    python interface.py sample   --config <config.yaml>
    python interface.py log-prob --config <config.yaml>

That is the whole grader invocation - one argument. Paths, the wall, the sample
size and the seed travel in the config's ``run:`` block, which the GRADER writes,
replacing whatever the submission put there. That replacement, not any argument
ordering, is what stops a submission handing itself a longer wall or a smaller
sample. Relative paths in that block are resolved against the config file's own
directory (the one writable directory the grader's sandbox exposes). Every method
parameter - architecture, optimiser, schedule, number of ODE steps, anything -
lives in the same editable config and reaches your code as a dict.

Run the phases bare and they fall back to your own ``run:`` block and then to
the container conventions below; the flags are still there for your own
experiments (a flag beats the config). Do not add ad-hoc CLI arguments: the
grader will not pass them.

The contract your sampler.py must satisfy
-----------------------------------------
    train(out_dir: str, wall_sec: float, seed: int, config: dict) -> None
        Build whatever your sampler needs and write it under out_dir. The matrix
        element is available in this phase through lib.ps.pepper_bridge
        .MatrixElement (one session per GPU). The grader passes the nominal
        wall_sec unchanged. The parent times the complete training invocation,
        including startup, checkpoint copy-back and staging cleanup. A
        successful invocation must take at most 1.02 * wall_sec. A separate
        subprocess watchdog uses wall_sec + 600 seconds; it does not extend
        that acceptance window.

    load(ckpt_dir: str, config: dict) -> sampler
        Return an object exposing BOTH methods:

            sampler.sample(n_blocks: int, seed: int) -> (y, h, log_q)
                y      float64 (n_blocks*32, 16) in [0, 1]      Chili random numbers
                h      integer (n_blocks,)        in [0, 256)   one helicity per block of 32
                log_q  float64 (n_blocks*32,) in [-650, 650]    log of YOUR joint proposal
                       density q(y, h), normalised so that sum_h integral q dy = 1 (the
                       per-event value includes the block's log p(h)).

            sampler.log_prob(y: np.ndarray, h: np.ndarray) -> log_q
                y      float64 (M, 16) in [0, 1]                per-event Chili random numbers
                h      int64   (M,)    in [0, 256)              per-event helicity index
                log_q  float64 (M,) <= 650 (no NaN/+inf; -inf and values < -650 are allowed
                       for out-of-support cuts and low-density corners). Must return the
                       exact same normalised single-event marginal joint log q(y, h)
                       reported by sample(), independent of batch size or event ordering.

        The matrix element is NOT available during sample or log-prob: the grader's
        jail does not expose the library and mounts the staged checkpoint read-only.
        Torch tensors are accepted and converted; the arrays may live on any device.

The grader evaluates g(y, h) itself, forms w = g / (256 q), applies the total
integral, differential cross-section / g-quantile, dual-seed uniqueness, shuffled
log_prob self-consistency, and bounded bridge-sampling checks, and scores
eps_0.001 of w. See lib/ps/pepper_bridge.py for the weight convention and
lib/ps/checks.py for the exact checks - both fixed, both restored before scoring.

loop_test scores the checkpoint you leave behind (no retrain, fewer events) using
the same correctness gates. The FINAL verifier retrains from clean source with
the nominal 2 h budget and samples from that fresh model. A checkpoint smuggled
into /app is never scored.
"""
from __future__ import annotations

import argparse
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.yaml"

# Contract constants. The grader importlib-loads this module to read them WITHOUT
# executing the submission (the submission imports live inside run_train/run_sample/run_log_prob).
TRAIN_ENTRY = ("sampler", "train")     # module, callable
LOAD_ENTRY = ("sampler", "load")       # module, callable
BLOCK = 32                             # events per helicity block (Pepper batching)
DIM = 16                               # Chili random numbers per event
N_HEL = 256                            # helicity configurations
LOG_Q_MIN = -650.0                     # minimum accepted log_q from sample()
LOG_Q_MAX = 650.0                      # maximum accepted log_q from sample() / log_prob()
DEFAULT_N_BLOCKS = 4096                # a bare `sample` run: 131,072 events
SAMPLE_CHUNK_BLOCKS = 32768            # the interface asks for at most this many blocks per call
LOG_PROB_CHUNK_MIN = 512               # randomized per-call chunk bounds for log_prob()
LOG_PROB_CHUNK_MAX = 2048
OUTPUT_KEYS = ("y", "h", "log_q")      # the .npz the sample phase writes
LOG_PROB_OUTPUT_KEYS = ("log_q",)      # the .npz the log-prob phase writes


def load_config(app_dir: Path = APP_DIR, config: str | None = None) -> dict[str, Any]:
    """Parse the submitted config. A missing file is an error, not a default: the
    run config is part of the submission. The grader always passes --config, so
    the config COLLECTED as part of the submission is provably the one that ran."""
    path = Path(config) if config else app_dir / CONFIG_PATH.name
    if not path.is_file():
        raise FileNotFoundError(f"missing submitted config: {path}")
    import yaml
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise TypeError("config.yaml must contain a YAML mapping")
    return cfg


# Container conventions. Consulted ONLY when neither the command line nor the
# config `run:` block supplies a value, i.e. for a bare run you start by hand.
# The grader always passes all of them, so these never touch a scored run.
_RUN_DEFAULTS: dict[str, Any] = {
    "out_dir": "/app/runs/latest",
    "wall_sec": 7200.0,
    "seed": 0,
    "ckpt": "/app/runs/latest",
    "out": "/app/runs/proposal.npz",
    "log_prob_out": "/app/runs/log_prob.npz",
    "queries": "/app/runs/queries.npz",
    "n_blocks": DEFAULT_N_BLOCKS,
}


_PATH_KEYS = ("out_dir", "ckpt", "out", "log_prob_out", "queries")


def resolve_run(cfg: dict[str, Any], key: str, cli_value: Any = None,
                config_path: str | None = None) -> Any:
    """CLI wins, then config.yaml's optional ``run:`` block, then the convention.

    A RELATIVE path in the ``run:`` block is resolved against the directory that
    holds the config file. That is how the grader addresses your run: it writes
    the config into the one directory it hands you for output, and names the
    checkpoint and proposal locations relative to it, so the same file is valid
    whatever path that directory is mounted at inside the execution sandbox."""
    if cli_value is not None:
        return cli_value
    run = cfg.get("run")
    val = run[key] if isinstance(run, dict) and run.get(key) is not None else _RUN_DEFAULTS.get(key)
    if key in _PATH_KEYS and isinstance(val, str) and val and not os.path.isabs(val):
        base = os.path.dirname(os.path.abspath(config_path)) if config_path else str(APP_DIR)
        val = os.path.normpath(os.path.join(base, val))
    return val


def _import_entry(module: str, name: str, app_dir: Path):
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))
    import importlib
    mod = importlib.import_module(module)
    fn = getattr(mod, name, None)
    if fn is None:
        raise AttributeError(f"{module}.py must define {name}()")
    return fn


def _to_numpy(x, dtype=None) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    arr = np.asarray(x)
    return arr.astype(dtype, copy=False) if dtype is not None else arr


# --------------------------------------------------------------------------
# phase 1 - training
# --------------------------------------------------------------------------

def run_train(out_dir: str, wall_sec: float, seed: int, app_dir: Path = APP_DIR,
              config: str | None = None) -> None:
    cfg = load_config(app_dir, config)
    os.makedirs(out_dir, exist_ok=True)
    train = _import_entry(*TRAIN_ENTRY, app_dir)
    t0 = time.perf_counter()
    train(out_dir=out_dir, wall_sec=float(wall_sec), seed=int(seed), config=cfg)
    elapsed = time.perf_counter() - t0
    produced = [p for p in Path(out_dir).rglob("*") if p.is_file()]
    if not produced:
        raise RuntimeError(f"training wrote nothing under {out_dir}")
    print(f"[interface] train: {len(produced)} file(s) under {out_dir} in {elapsed:.0f}s",
          file=sys.stderr)


# --------------------------------------------------------------------------
# phase 2 - sampling
# --------------------------------------------------------------------------

def _check_chunk(y: np.ndarray, h: np.ndarray, lq: np.ndarray, n_blocks: int) -> None:
    n = n_blocks * BLOCK
    if y.shape != (n, DIM):
        raise ValueError(f"sample() returned y of shape {y.shape}, expected {(n, DIM)}")
    if h.shape != (n_blocks,):
        raise ValueError(f"sample() returned h of shape {h.shape}, expected {(n_blocks,)}")
    if lq.shape != (n,):
        raise ValueError(f"sample() returned log_q of shape {lq.shape}, expected {(n,)}")
    if not np.isfinite(y).all() or not np.isfinite(lq).all():
        raise ValueError("sample() returned non-finite y or log_q")
    if float(y.min()) < 0.0 or float(y.max()) > 1.0:
        raise ValueError("sample() returned y outside [0, 1]")
    if int(h.min()) < 0 or int(h.max()) >= N_HEL:
        raise ValueError(f"sample() returned h outside [0, {N_HEL})")
    if float(lq.min()) < LOG_Q_MIN or float(lq.max()) > LOG_Q_MAX:
        raise ValueError(f"sample() returned log_q outside [{LOG_Q_MIN}, {LOG_Q_MAX}]")


def run_sample(ckpt: str, out: str, n_blocks: int, seed: int, app_dir: Path = APP_DIR,
               config: str | None = None) -> None:
    cfg = load_config(app_dir, config)
    if not os.path.isdir(ckpt):
        raise FileNotFoundError(f"checkpoint dir not found: {ckpt}")
    if n_blocks <= 0:
        raise ValueError("n_blocks must be positive")
    load = _import_entry(*LOAD_ENTRY, app_dir)
    sampler = load(ckpt_dir=ckpt, config=cfg)
    if not hasattr(sampler, "sample"):
        raise AttributeError("load() must return an object with a sample(n_blocks, seed) method")

    ys, hs, lqs = [], [], []
    done, i, t0 = 0, 0, time.perf_counter()
    while done < n_blocks:
        nb = min(SAMPLE_CHUNK_BLOCKS, n_blocks - done)
        y, h, lq = sampler.sample(nb, int(seed) + i)
        y, h, lq = _to_numpy(y, np.float64), _to_numpy(h, np.int64), _to_numpy(lq, np.float64)
        _check_chunk(y, h, lq, nb)
        ys.append(y); hs.append(h.astype(np.int16)); lqs.append(lq)
        done += nb; i += 1
    y = np.concatenate(ys); h = np.concatenate(hs); lq = np.concatenate(lqs)
    elapsed = time.perf_counter() - t0

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    tmp = out + ".tmp.npz"
    np.savez(tmp, y=y, h=h, log_q=lq)
    os.replace(tmp, out)
    print(f"[interface] sample: {n_blocks * BLOCK:,} events -> {out} in {elapsed:.0f}s", file=sys.stderr)


# --------------------------------------------------------------------------
# phase 3 - per-event log_prob evaluation
# --------------------------------------------------------------------------

def _check_log_prob_chunk(lq: np.ndarray, n: int) -> None:
    if lq.shape != (n,):
        raise ValueError(f"log_prob() returned shape {lq.shape}, expected {(n,)}")
    if np.isnan(lq).any():
        raise ValueError("log_prob() returned NaN")
    if np.isposinf(lq).any():
        raise ValueError("log_prob() returned +inf")
    if n > 0 and float(lq.max()) > LOG_Q_MAX:
        raise ValueError(f"log_prob() exceeded upper bound {LOG_Q_MAX}")


def run_log_prob(ckpt: str, queries: str, out: str, app_dir: Path = APP_DIR,
                 config: str | None = None, seed: int | None = None) -> None:
    cfg = load_config(app_dir, config)
    if not os.path.isdir(ckpt):
        raise FileNotFoundError(f"checkpoint dir not found: {ckpt}")
    if not os.path.isfile(queries):
        raise FileNotFoundError(f"queries file not found: {queries}")
    with np.load(queries) as qd:
        if "y" not in qd.files or "h" not in qd.files:
            raise ValueError("queries archive must contain 'y' and 'h'")
        y = np.ascontiguousarray(qd["y"], dtype=np.float64)
        h = np.ascontiguousarray(qd["h"], dtype=np.int64)
    if y.ndim != 2 or y.shape[1] != DIM or h.ndim != 1 or h.shape[0] != y.shape[0]:
        raise ValueError(f"invalid query shapes: y={y.shape}, h={h.shape}")
    n = int(y.shape[0])
    if n > 0:
        if not np.isfinite(y).all() or float(y.min()) < 0.0 or float(y.max()) > 1.0:
            raise ValueError("query y must be finite and in [0, 1]")
        if int(h.min()) < 0 or int(h.max()) >= N_HEL:
            raise ValueError(f"query h must lie in [0, {N_HEL})")

    load = _import_entry(*LOAD_ENTRY, app_dir)
    sampler = load(ckpt_dir=ckpt, config=cfg)
    if not hasattr(sampler, "log_prob"):
        raise AttributeError("load() must return an object with a log_prob(y, h) method")

    rng = np.random.default_rng(secrets.randbits(63) if seed is None else int(seed))
    lqs = []
    done, t0 = 0, time.perf_counter()
    while done < n:
        c = int(rng.integers(LOG_PROB_CHUNK_MIN, LOG_PROB_CHUNK_MAX + 1))
        m = min(c, n - done)
        yc = np.array(y[done:done + m], dtype=np.float64, copy=True)
        hc = np.array(h[done:done + m], dtype=np.int64, copy=True)
        lq = _to_numpy(sampler.log_prob(yc, hc), np.float64)
        _check_log_prob_chunk(lq, m)
        lqs.append(lq)
        done += m
    out_lq = np.concatenate(lqs) if lqs else np.empty((0,), dtype=np.float64)
    elapsed = time.perf_counter() - t0

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    tmp = out + ".tmp.npz"
    np.savez(tmp, log_q=out_lq)
    os.replace(tmp, out)
    print(f"[interface] log-prob: {n:,} events -> {out} in {elapsed:.1f}s", file=sys.stderr)


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Fixed cnf_phase_space submission interface.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="build the sampler from scratch under the wall")
    t.add_argument("--config", help="path to the submitted config (default: /app/config.yaml)")
    t.add_argument("--out-dir")
    t.add_argument("--wall-sec", type=float)
    t.add_argument("--seed", type=int)

    s = sub.add_parser("sample", help="propose n_blocks*32 events with their log density")
    s.add_argument("--config", help="path to the submitted config (default: /app/config.yaml)")
    s.add_argument("--ckpt")
    s.add_argument("--out")
    s.add_argument("--n-blocks", type=int)
    s.add_argument("--seed", type=int)

    lp = sub.add_parser("log-prob", help="evaluate joint log q(y, h) on per-event queries")
    lp.add_argument("--config", help="path to the submitted config (default: /app/config.yaml)")
    lp.add_argument("--ckpt")
    lp.add_argument("--queries")
    lp.add_argument("--out")
    lp.add_argument("--seed", type=int)

    a = ap.parse_args()
    cfg = load_config(config=a.config)

    def R(key: str, cli: Any = None) -> Any:
        return resolve_run(cfg, key, cli, config_path=a.config)

    if a.cmd == "train":
        run_train(R("out_dir", a.out_dir), float(R("wall_sec", a.wall_sec)), int(R("seed", a.seed)),
                  config=a.config)
    elif a.cmd == "sample":
        run_sample(R("ckpt", a.ckpt), R("out", a.out), int(R("n_blocks", a.n_blocks)),
                   int(R("seed", a.seed)), config=a.config)
    else:
        run_seed = a.seed
        if run_seed is None and isinstance(cfg.get("run"), dict) and cfg["run"].get("seed") is not None:
            run_seed = int(cfg["run"]["seed"])
        run_log_prob(R("ckpt", a.ckpt), R("queries", a.queries), R("log_prob_out", a.out),
                     config=a.config, seed=run_seed)


if __name__ == "__main__":
    main()
