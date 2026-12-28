"""Load QC-owned five-clock normalization, with no fallback reference values.

The manifest's digest binds its contents, not the identity of its publisher.
Authority comes from installation in the grader's private, immutable assets.
Creating and approving that asset still requires the measured runtime, noise,
dense-clock comparison and specified ladder checks.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from .step_3_scorer import Calibration, REFERENCE, checked_point
from .system import SIZES


def content_digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sha256_string(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


@dataclass(frozen=True)
class FrozenCalibration:
    clock_periods_ps: tuple[float, ...]
    payload_bits: int
    evaluation_sha256: str
    manifest_sha256: str
    normalization: Calibration
    baseline_cycles: dict[int, int]


def load_calibration(path: Path, *, evaluation_sha256: str,
                     payload_bits: int) -> FrozenCalibration:
    if not sha256_string(evaluation_sha256):
        raise ValueError("The evaluator configuration needs a SHA256 identity")
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or set(raw) != {"contents", "sha256"}:
        raise ValueError("Expected the private QC calibration envelope")
    data = raw["contents"]
    if not isinstance(data, dict) or content_digest(data) != raw["sha256"]:
        raise ValueError("QC calibration content digest mismatch")
    expected = {"format", "release_blocked", "evaluation_sha256", "payload_bits",
                "reference", "anchor_index", "baseline_rtl_sha256", "baseline_cycles", "points"}
    if set(data) != expected or type(data["format"]) is not int or data["format"] != 1:
        raise ValueError("Unexpected QC calibration schema")
    if data["release_blocked"] is not False:
        raise ValueError("QC calibration has not passed its release checks")
    if (data["evaluation_sha256"] != evaluation_sha256
            or type(payload_bits) is not int or payload_bits not in (128, 256, 512)
            or type(data["payload_bits"]) is not int or data["payload_bits"] != payload_bits):
        raise ValueError("Calibration belongs to a different evaluator or payload width")
    if (data["reference"] != list(REFERENCE) or type(data["anchor_index"]) is not int
            or data["anchor_index"] != 2 or not sha256_string(data["baseline_rtl_sha256"])):
        raise ValueError("Calibration must use the third Multiplane clock and fixed reference box")
    raw_cycles = data["baseline_cycles"]
    expected_sizes = {str(size) for size in SIZES}
    if (not isinstance(raw_cycles, dict) or set(raw_cycles) != expected_sizes
            or any(type(raw_cycles[str(size)]) is not int or raw_cycles[str(size)] <= 0
                   for size in SIZES)):
        raise ValueError("Calibration must bind positive baseline total_cycles for all six sizes")
    baseline_cycles = {size: raw_cycles[str(size)] for size in SIZES}
    points = data["points"]
    if not isinstance(points, list) or len(points) != 5:
        raise ValueError("All five fixed clock outcomes must be recorded")
    periods, baseline, by_index, receipts = [], [], [], set()
    for point in points:
        if (not isinstance(point, dict)
                or set(point) != {"clock_ps", "costs", "receipt_sha256"}
                or not sha256_string(point["receipt_sha256"])):
            raise ValueError("Malformed baseline implementation outcome")
        period = point["clock_ps"]
        if (type(period) not in (int, float) or not math.isfinite(period)
                or not 100 <= period <= 10000):
            raise ValueError("Invalid frozen clock target")
        periods.append(float(period))
        receipts.add(point["receipt_sha256"])
        costs = None if point["costs"] is None else checked_point(point["costs"], positive=True)
        by_index.append(costs)
        if costs is not None:
            baseline.append(costs)
    if len(receipts) != 5 or any(a <= b for a, b in zip(periods, periods[1:])):
        raise ValueError("Five distinct runs must be ordered from loose to strict clock targets")
    if by_index[2] is None:
        raise ValueError("The third-clock Multiplane normalization point must be valid")
    anchor = by_index[2]
    normalization = Calibration(anchor, tuple(baseline))
    if not math.isfinite(normalization.denominator) or normalization.denominator <= 0:
        raise ValueError("The signed hypervolume denominator must be positive")
    return FrozenCalibration(tuple(periods), payload_bits, evaluation_sha256,
                             raw["sha256"], normalization, baseline_cycles)
