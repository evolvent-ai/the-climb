"""Deterministic per-identity randomness.

Every trajectory identity ``j`` of a case owns one Philox stream. Its uniforms
are drawn as a fixed ``(n_slots, 3)`` table of *reserved triples* — event
threshold, channel selector, auxiliary variate — indexed by decision slot:

    slot 0            sampling initialisation
    slot 2n-1         the primary decision of endpoint n   (n = 1..N)
    slot 2n           the transient decision of endpoint n

Reserving the whole table up front is what makes a skipped decision (no sampling
init, no transient at a non-output endpoint, a branch that never exists) unable
to shift any later random number: unused rows are simply never read.

Coupling never creates or destroys draws. Pairs are fixed as
``(0,1), (2,3), ...``; the *lower* slot of a pair is the shared source, the upper
slot still reserves and discards its own table, and then reads the lower slot's
uniforms componentwise (``PAIR_CRN``) or their complements ``1-u``
(``PAIR_ANTITHETIC``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

def _trajectory_domain() -> bytes:
    path = Path(__file__).with_name("scientific_domains.json")
    if not path.is_file() and path.parent.parent.name == "environment":
        path = path.parents[2] / "tests/_handout/oqmd/scientific_domains.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "417bce9d2c861b3de31acc236007d717abc1c34bd5bb9505d81ea28694563aa6":
        raise ValueError("trajectory domain differs from its pinned scientific preimage")
    return json.loads(raw)["domains"]["trajectory"].encode("ascii")


DOMAIN = _trajectory_domain()


def derive_seed(label: str, case_id: str, slot: int) -> int:
    """128-bit Philox key for ``(panel label, case, identity slot)``."""
    h = hashlib.shake_256()
    h.update(DOMAIN)
    h.update(len(label).to_bytes(1, "big"))
    h.update(label.encode("ascii"))
    h.update(len(case_id).to_bytes(1, "big"))
    h.update(case_id.encode("ascii"))
    h.update(int(slot).to_bytes(2, "big"))
    return int.from_bytes(h.digest(16), "little")


def triple_table(label: str, case_id: str, slot: int, n_slots: int) -> np.ndarray:
    """The reserved ``(n_slots, 3)`` uniform table of one identity."""
    gen = np.random.Generator(np.random.Philox(key=derive_seed(label, case_id, slot)))
    return gen.random((n_slots, 3))


def resolve_table(label: str, case_id: str, slot: int, n_slots: int,
                  coupling: str) -> np.ndarray:
    """The table an identity actually *consumes* under ``coupling``."""
    own = triple_table(label, case_id, slot, n_slots)
    if coupling == "INDEPENDENT" or slot % 2 == 0:
        return own
    partner = triple_table(label, case_id, slot - 1, n_slots)
    if coupling == "PAIR_CRN":
        return partner
    if coupling == "PAIR_ANTITHETIC":
        return 1.0 - partner
    raise ValueError(f"unknown coupling {coupling!r}")


def n_slots_for(n_steps: int) -> int:
    return 2 * n_steps + 1


def primary_slot(n: int) -> int:
    return 2 * n - 1


def transient_slot(n: int) -> int:
    return 2 * n


INIT_SLOT = 0
