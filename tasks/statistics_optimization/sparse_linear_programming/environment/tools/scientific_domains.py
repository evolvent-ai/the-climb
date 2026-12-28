"""Load the pinned original seed domains staged from the scientific archive."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path


@lru_cache(maxsize=1)
def _domains() -> dict[str, str]:
    raw = Path(__file__).with_name("scientific_domains.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "0f08e6a255f1df2f2582b46c24d2f84eab50a6d3f14e8286978ff3f9c998496b":
        raise ValueError("scientific domain configuration differs from its original preimages")
    return json.loads(raw)["domains"]


def scientific_domain(name: str) -> bytes:
    return _domains()[name].encode("ascii")
