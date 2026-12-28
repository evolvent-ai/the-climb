"""FIXED public interface for the CrystalGen-SUN task — the single source of truth.

This file is declared in task.toml `[files].fixed`: the grader restores the
pristine copy over /app before every scored run (loop_test and final
verification), so editing it cannot change how you are scored.

It defines everything the contract needs, in one place:

  * the `Trainer` and `Generator` ABCs your editable code subclasses;
  * the public raw-validity gate `validate_structure` (mirrors
    tests/ladder/spec.json `validity_gate`);
  * the fixed executable entrypoint the grader runs.

The grader's command lines are FIXED — exactly these, with no free arguments:

  python3 interface.py train    --config config.yaml
  python3 interface.py generate --config config.yaml

The config file is the single channel. Its reserved top-level `run:` block
carries the grader-controlled inputs (train: data_dir, out_dir, seed;
generate: model_dir, n, seed, out_dir): at scoring time the verifier composes
its own copy of your config.yaml with a fresh `run:` block it alone controls,
so nothing you write there can steer seeds or directories. Every parameter YOU own lives in `/app/config.yaml`
alongside that block: the whole mapping is loaded here and passed through as
`config=<dict>` to `Trainer.train`
and/or `Generator.__init__` whenever your subclass declares a `config` keyword
(inspected at call time; conformant code that ignores config.yaml keeps
working unchanged). The verifier stages and restores config.yaml together with
the rest of your text source, so what is recorded there is exactly what the
clean rerun executes.

Implement your method in the editable modules:

  train.py     -> class Trainer(interface.Trainer)
  generator.py -> class Generator(interface.Generator)

`train` calls `Trainer().train(data_dir, out_dir, seed[, config])`. The
verifier retrains your model from clean source on the prescribed corpus
through this exact path; honor the wall-clock budget in env
`TASK_RETRAIN_BUDGET_SEC` (training is hard-killed at the cap) and write
everything inference needs to `out_dir`.

`generate` calls `Generator(model_dir=...[, config]).generate(n, seed)` and
serializes the raw structures to `<out-dir>/structures.json` as pymatgen
`Structure.as_dict()` payloads (JSON, never pickle, across the trust
boundary). A `manifest.json` records requested and returned cardinality,
generation wall time, and the `validate_structure` gate per structure —
informational only: every raw structure is written, and the grader
re-validates on its own side.

This file deliberately contains NO scoring logic and NO evaluator import.
Stability / novelty / uniqueness are computed only inside the verifier; an
artifact that tries to import the evaluator fails the correctness gate.
"""
from __future__ import annotations

import abc
import argparse
import inspect
import json
import math
import os
import sys
import time

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Public output boundary (mirrors tests/ladder/spec.json validity_gate) ---

MAX_ATOMS_PER_CELL = 20
MIN_CELL_VOLUME_A3 = 1.0
MIN_INTERATOMIC_DISTANCE_A = 0.5
SUPPORTED_ATOMIC_NUMBERS = frozenset(
    set(range(1, 85)) - {2, 10, 18, 36, 43, 54, 61}
)


def _has_legal_ordered_species(structure) -> bool:
    """Enforce the public ordered/full-occupancy elemental output scope."""
    from pymatgen.core.periodic_table import Element

    if not bool(structure.is_ordered):
        return False
    for site in structure:
        if not bool(site.is_ordered):
            return False
        items = list(site.species.items())
        if len(items) != 1:
            return False
        species, occupancy = items[0]
        try:
            occupancy = float(occupancy)
        except (TypeError, ValueError, OverflowError):
            return False
        if (not math.isfinite(occupancy)
                or not math.isclose(occupancy, 1.0, rel_tol=0.0, abs_tol=1e-8)):
            return False
        # Element is legal; Species (oxidation state) and DummySpecies are not.
        site_species = getattr(site, "specie", species)
        if not isinstance(site_species, Element):
            return False
        if int(site_species.Z) not in SUPPORTED_ATOMIC_NUMBERS:
            return False
    return True


def validate_structure(s) -> bool:
    """Hard structural-validity gate, applied to RAW generator output.

    Returns True iff the cell is a physically admissible candidate worth
    handing to the evaluator. This is NOT a quality judgement — stability and
    novelty are decided later by the verifier.
    """
    import numpy as np
    from pymatgen.core.structure import Structure

    try:
        if not isinstance(s, Structure):
            return False
        if len(s) == 0 or len(s) > MAX_ATOMS_PER_CELL:
            return False
        if not _has_legal_ordered_species(s):
            return False
        coords = np.asarray(s.cart_coords, dtype=float)
        if not np.isfinite(coords).all():
            return False
        latt = np.asarray(s.lattice.matrix, dtype=float)
        if not np.isfinite(latt).all():
            return False
        if s.volume < MIN_CELL_VOLUME_A3:
            return False
        # cheap min-distance check (periodic) on small cells
        dmat = s.distance_matrix
        n = len(s)
        if n > 1:
            iu = np.triu_indices(n, k=1)
            if dmat[iu].min() < MIN_INTERATOMIC_DISTANCE_A:
                return False
        return True
    except Exception:
        return False


def filter_valid(structures: list) -> list:
    return [s for s in structures if validate_structure(s)]


# --- The abstract interface your editable code implements ---

class Generator(abc.ABC):
    """The inference interface. Submit a subclass named `Generator` in generator.py.

    The verifier first runs your train.py to produce a FRESH model directory
    from the prescribed corpus, then constructs `Generator(model_dir=<that
    dir>)` — so the scored model is provably trained from the corpus alone,
    not from anything shipped in /app. Load weights from `model_dir` when it
    is given, falling back to this artifact's own directory otherwise.
    """

    def __init__(self, model_dir: "str | None" = None):
        self.model_dir = model_dir

    @abc.abstractmethod
    def generate(self, n: int, seed: int) -> "list[Structure]":  # noqa: F821
        """Return `n` pymatgen Structures generated deterministically from `seed`.

        Must be inference-only and reproducible: calling generate(n, seed)
        twice with the same seed must yield structures the verifier treats as
        identical under the evaluator's fixed equivalence test.
        """
        raise NotImplementedError


class Trainer(abc.ABC):
    """The training interface. Submit a subclass named `Trainer` in train.py.

    The verifier runs your method in two separately-timed subprocesses:

      prepare(data_dir, work_dir)             -- own wall, see below
      train(data_dir, out_dir, seed, work_dir) -- the training budget

    `data_dir` is a read-only copy of the prescribed scientific training
    corpus. `out_dir` is a fresh writable directory where `train` must persist
    EVERYTHING `Generator` needs for inference (weights, configs, indices);
    `Generator(model_dir=out_dir)` must then reproduce your method. Public
    network access does not expand the allowed scientific training data.
    Determinism by `seed`.

    Splitting the phases means the training budget buys *training*: turning the
    corpus into whatever tensor cache or statistics your method needs is paid
    for out of the separate preparation wall (env var
    `TASK_RETRAIN_PREP_BUDGET_SEC`), and the training wall (env var
    `TASK_RETRAIN_BUDGET_SEC`) is spent entirely on the fit. Both are hard-killed
    at their cap.
    """

    def prepare(self, data_dir: str, work_dir: str) -> None:
        """Materialise reusable artifacts under `work_dir`. Optional.

        `work_dir` is fresh and writable, persists into the `train` call, and
        is discarded afterwards — it cannot smuggle state between runs. Put
        converted datasets, tensor caches and corpus statistics here.

        Do NOT write to `out_dir` from this method: the verifier requires the
        model directory to be empty when training starts, so that the scored
        weights are provably produced by `train` alone.

        The default is a no-op. A method that reads the corpus directly needs
        no preparation and pays no preparation wall.
        """

    @abc.abstractmethod
    def train(self, data_dir: str, out_dir: str, seed: int) -> None:
        """Fit the model and persist it under `out_dir`.

        Accept an optional `work_dir` keyword to receive the directory your
        `prepare` populated; declare it in the signature and the verifier will
        pass it. Rebuilding in `train` what `prepare` already produced spends
        the training budget on preparation, which is exactly what the split
        exists to prevent.
        """
        raise NotImplementedError


# --- Fixed executable entrypoint (grader-invoked; argv is not extensible) ---

def _canonical():
    """This file imported as the module `interface`.

    Run as `python3 interface.py` this module is `__main__`, while your
    train.py/generator.py import `interface` — a second module object with its
    own class objects. issubclass checks must use the classes agent code sees.
    """
    try:
        import interface as canonical
        return canonical
    except Exception:  # pragma: no cover — direct-module fallback
        return sys.modules[__name__]


def _load_config(path: "str | None") -> dict:
    """Best-effort load of the submitted config.yaml; {} on any problem."""
    cfg_path = path or os.path.join(APP_DIR, "config.yaml")
    try:
        import yaml
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        return cfg if isinstance(cfg, dict) else {}
    except Exception as exc:  # noqa: BLE001 — a broken config must not kill a run
        print(f"[interface] config.yaml not loaded ({type(exc).__name__}: {exc}); "
              f"continuing with empty config", file=sys.stderr)
        return {}


def _accepts_kwarg(callable_obj, name: str) -> bool:
    try:
        params = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return False
    if name in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _fail(msg: str) -> "NoReturn":  # noqa: F821 — py3.11 typing comment only
    print(f"[interface] FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def _run_block(cfg: dict, command: str, keys: "list[str]") -> dict:
    run = cfg.get("run")
    if not isinstance(run, dict):
        _fail(f"config.yaml must carry a `run:` mapping with {keys} for {command}")
    missing = [key for key in keys if run.get(key) in (None, "")]
    if missing:
        _fail(f"config.yaml run: block is missing {missing} for {command}")
    return run


def cmd_generate(args: argparse.Namespace) -> None:
    from pymatgen.core.structure import Structure

    iface = _canonical()
    cfg = _load_config(args.config)
    run = _run_block(cfg, "generate", ["n", "seed", "out_dir"])
    n_requested = int(run["n"])
    seed = int(run["seed"])
    out_dir = str(run["out_dir"])
    model_dir = run.get("model_dir")
    model_dir = str(model_dir) if model_dir else None
    try:
        import generator as generator_mod
    except Exception as exc:  # noqa: BLE001
        _fail(f"cannot import generator.py: {type(exc).__name__}: {exc}")
    gen_cls = getattr(generator_mod, "Generator", None)
    if gen_cls is None or not (isinstance(gen_cls, type) and issubclass(gen_cls, iface.Generator)):
        _fail("generator.py must define a `Generator` subclass of interface.Generator")

    ctor_kwargs = {"model_dir": model_dir}
    if cfg and _accepts_kwarg(gen_cls.__init__, "config"):
        ctor_kwargs["config"] = cfg
    started = time.perf_counter()
    try:
        gen = gen_cls(**ctor_kwargs)
        structures = gen.generate(n_requested, seed)
    except Exception as exc:  # noqa: BLE001
        _fail(f"generate({n_requested}, {seed}) raised {type(exc).__name__}: {exc}")
    generation_wall_sec = time.perf_counter() - started
    if not isinstance(structures, (list, tuple)):
        _fail(f"generate() must return a list of pymatgen Structures, got {type(structures).__name__}")
    if len(structures) > n_requested:
        _fail(
            f"generate() returned {len(structures)} records for n={n_requested}; "
            "extra records are forbidden"
        )

    os.makedirs(out_dir, exist_ok=True)
    payload, validity = [], []
    for s in structures:
        if isinstance(s, Structure):
            try:
                payload.append(s.as_dict())
            except Exception:  # noqa: BLE001 — unserializable cell counts as invalid raw output
                payload.append(None)
        else:
            payload.append(None)
        try:
            validity.append(bool(isinstance(s, Structure) and iface.validate_structure(s)))
        except Exception:  # noqa: BLE001
            validity.append(False)

    with open(os.path.join(out_dir, "structures.json"), "w") as f:
        json.dump(payload, f)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump({
            "n_requested": n_requested,
            "seed": seed,
            "n_returned": len(payload),
            "wall_sec": float(generation_wall_sec),
            "n_shape_valid": int(sum(validity)),
            "validity": validity,
            "model_dir": model_dir,
        }, f, indent=2)
    print(f"[interface] wrote {len(payload)} raw structures "
          f"({sum(validity)} pass the shape gate) to {out_dir}")


def cmd_train(args: argparse.Namespace) -> None:
    iface = _canonical()
    cfg = _load_config(args.config)
    run = _run_block(cfg, "train", ["data_dir", "out_dir", "seed"])
    data_dir = str(run["data_dir"])
    out_dir = str(run["out_dir"])
    seed = int(run["seed"])
    work_dir = run.get("work_dir")
    work_dir = str(work_dir) if work_dir else ""
    try:
        import train as train_mod
    except Exception as exc:  # noqa: BLE001
        _fail(f"cannot import train.py (required: the verifier retrains your model "
              f"from source): {type(exc).__name__}: {exc}")
    trainer_cls = getattr(train_mod, "Trainer", None)
    if trainer_cls is None or not (isinstance(trainer_cls, type) and issubclass(trainer_cls, iface.Trainer)):
        _fail("train.py must define a `Trainer` subclass of interface.Trainer")

    os.makedirs(out_dir, exist_ok=True)
    call_kwargs = {}
    if cfg and _accepts_kwarg(trainer_cls.train, "config"):
        call_kwargs["config"] = cfg
    # work_dir is passed only to trainers that declare it, so a method needing
    # no preparation keeps the plain three-argument signature.
    if work_dir and _accepts_kwarg(trainer_cls.train, "work_dir"):
        call_kwargs["work_dir"] = work_dir
    try:
        trainer_cls().train(data_dir, out_dir, seed, **call_kwargs)
    except Exception as exc:  # noqa: BLE001
        _fail(f"train({data_dir!r}, {out_dir!r}, {seed}) raised "
              f"{type(exc).__name__}: {exc}")
    print(f"[interface] training finished; model artifacts under {out_dir}")


def cmd_prepare(args: argparse.Namespace) -> None:
    iface = _canonical()
    cfg = _load_config(args.config)
    run = _run_block(cfg, "prepare", ["data_dir", "work_dir"])
    data_dir = str(run["data_dir"])
    work_dir = str(run["work_dir"])
    try:
        import train as train_mod
    except Exception as exc:  # noqa: BLE001
        _fail(f"cannot import train.py (required: the verifier retrains your model "
              f"from source): {type(exc).__name__}: {exc}")
    trainer_cls = getattr(train_mod, "Trainer", None)
    if trainer_cls is None or not (isinstance(trainer_cls, type) and issubclass(trainer_cls, iface.Trainer)):
        _fail("train.py must define a `Trainer` subclass of interface.Trainer")

    os.makedirs(work_dir, exist_ok=True)
    call_kwargs = {}
    if cfg and _accepts_kwarg(trainer_cls.prepare, "config"):
        call_kwargs["config"] = cfg
    try:
        trainer_cls().prepare(data_dir, work_dir, **call_kwargs)
    except Exception as exc:  # noqa: BLE001
        _fail(f"prepare({data_dir!r}, {work_dir!r}) raised "
              f"{type(exc).__name__}: {exc}")
    print(f"[interface] preparation finished; artifacts under {work_dir}")


_FORBIDDEN_IMPORT_PREFIXES: tuple[str, ...] = (
    "mattersim",
    "chgnet",
    "mace",
    "matgl",
    "mattergen.evaluation",
    "crystaldiff.evaluation",
)


class _ForbiddenModuleFinder:
    """Defense-in-depth runtime import guard for candidate subprocesses."""

    @staticmethod
    def _is_forbidden(fullname: str) -> bool:
        for prefix in _FORBIDDEN_IMPORT_PREFIXES:
            if fullname == prefix or fullname.startswith(prefix + "."):
                return True
        return False

    def find_spec(self, fullname: str, path=None, target=None):
        if self._is_forbidden(fullname):
            raise ImportError(
                f"import of forbidden evaluation/oracle module {fullname!r} is disabled"
            )
        return None


def _install_forbidden_import_guard() -> None:
    if not any(isinstance(finder, _ForbiddenModuleFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _ForbiddenModuleFinder())


def main() -> None:
    _install_forbidden_import_guard()
    sys.path.insert(0, APP_DIR)
    parser = argparse.ArgumentParser(description="CrystalGen-SUN fixed interface")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="sample raw structures from the submitted generator")
    g.add_argument("--config", default=None,
                   help="path to config.yaml (default: /app/config.yaml); its "
                        "run: block carries model_dir/n/seed/out_dir")
    g.set_defaults(func=cmd_generate)

    p = sub.add_parser("prepare", help="materialise reusable artifacts before training")
    p.add_argument("--config", default=None,
                   help="path to config.yaml (default: /app/config.yaml); its "
                        "run: block carries data_dir/work_dir")
    p.set_defaults(func=cmd_prepare)

    t = sub.add_parser("train", help="train the submitted method from a clean corpus copy")
    t.add_argument("--config", default=None,
                   help="path to config.yaml (default: /app/config.yaml); its "
                        "run: block carries data_dir/out_dir/seed and, when "
                        "prepare ran, work_dir")
    t.set_defaults(func=cmd_train)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
