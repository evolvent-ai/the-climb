"""FIXED training-boundary enforcement.

This file is the executable half of the task's anti-leak contract. The other
half is structural: the hidden test chains live only under ``/opt/task_grader``
and are never mounted into ``/data``, so during the verifier's retrain the test
structures are simply absent from the filesystem.

This module closes the remaining hole - a training loop that walks ``/data``
directly, or hard-codes chain ids. Every read of a training structure goes
through :func:`ChainManifest.structure_path`, which refuses anything outside the
grader-issued manifest, and :func:`ChainManifest.assert_within_budget` is called
by the grader after training to confirm the set of chains actually touched is a
subset of what was issued.

It does NOT defend against a backbone->sequence lookup table embedded in the
submission: that table is consulted at *design* time on the hidden backbones the
grader hands over, so no training-side control can see it. That attack is
handled separately by the memorisation gate in the verifier, which tests pool
statistics of the designs themselves.
"""
from __future__ import annotations

import json
import os

DEFAULT_MANIFEST_DIR = os.environ.get("TASK_MANIFEST_DIR", "/data/cath/manifests")
DEFAULT_STRUCTURE_DIR = os.environ.get("TASK_STRUCTURE_DIR", "/data/cath/structures")


class ManifestError(RuntimeError):
    """Fail-closed marker: an out-of-manifest access or a malformed manifest."""


class ChainManifest:
    """The set of chains a given phase is permitted to read."""

    def __init__(self, name: str, chains: list[str], structure_dir: str) -> None:
        if not chains:
            raise ManifestError(f"manifest {name!r} is empty")
        self.name = name
        self.chains = list(chains)
        self._allowed = frozenset(chains)
        self.structure_dir = structure_dir
        self._touched: set[str] = set()

    # -- construction -------------------------------------------------------

    @classmethod
    def load(cls, split: str, *, manifest_dir: str | None = None,
             structure_dir: str | None = None) -> "ChainManifest":
        mdir = manifest_dir or DEFAULT_MANIFEST_DIR
        path = os.path.join(mdir, f"{split}.json")
        if not os.path.isfile(path):
            raise ManifestError(f"no manifest for split {split!r} at {path}")
        with open(path) as f:
            doc = json.load(f)
        chains = doc.get("chains")
        if not isinstance(chains, list) or not all(isinstance(c, str) for c in chains):
            raise ManifestError(f"{path}: 'chains' must be a list of strings")
        return cls(name=split, chains=chains,
                   structure_dir=structure_dir or DEFAULT_STRUCTURE_DIR)

    # -- access -------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.chains)

    def __contains__(self, chain_id: str) -> bool:
        return chain_id in self._allowed

    def structure_path(self, chain_id: str) -> str:
        """Resolve a chain to its structure file, refusing anything unissued.

        This is the only sanctioned way to reach a structure. Reading /data by
        hand bypasses the ledger and will trip
        :meth:`assert_within_budget` at scoring time.
        """
        if chain_id not in self._allowed:
            raise ManifestError(
                f"chain {chain_id!r} is not in the {self.name!r} manifest - "
                f"training may only read chains issued by the grader")
        self._touched.add(chain_id)
        # PER-CHAIN files, not per-entry. 69 PDB entries carry chains on both
        # sides of the split, so a whole-entry file under /data would ship 83
        # test chains' coordinates and native sequences with it. Each file here
        # contains exactly one chain.
        for suffix in (".cif.gz", ".cif"):
            path = os.path.join(self.structure_dir, f"{chain_id}{suffix}")
            if os.path.isfile(path):
                return path
        raise ManifestError(
            f"structure missing for {chain_id!r} under {self.structure_dir}")

    @property
    def touched(self) -> frozenset[str]:
        return frozenset(self._touched)

    # -- audit --------------------------------------------------------------

    def assert_within_budget(self, extra_allowed: "ChainManifest | None" = None) -> None:
        """Fail closed if anything outside the issued set was resolved."""
        allowed = set(self._allowed)
        if extra_allowed is not None:
            allowed |= set(extra_allowed._allowed)
        stray = self._touched - allowed
        if stray:
            raise ManifestError(
                f"training touched {len(stray)} chain(s) outside the manifest: "
                f"{sorted(stray)[:5]}")

    def write_receipt(self, path: str) -> None:
        """Record what was read, for the grader's post-hoc audit."""
        with open(path, "w") as f:
            json.dump({"manifest": self.name,
                       "issued": len(self.chains),
                       "touched": sorted(self._touched)}, f)


def load_train_val(**kw) -> tuple[ChainManifest, ChainManifest]:
    """The only two manifests a submission is ever given."""
    return ChainManifest.load("train", **kw), ChainManifest.load("val", **kw)


__all__ = ["ManifestError", "ChainManifest", "load_train_val",
           "DEFAULT_MANIFEST_DIR", "DEFAULT_STRUCTURE_DIR"]
