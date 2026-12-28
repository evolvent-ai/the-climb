"""Trusted typed parameter domain and the canonical configuration used by EDA jobs."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

Domain = dict[str, object]
Configuration = dict[str, bool | int | float]
DOMAIN_PATH = Path(__file__).resolve().parents[1] / "_handout" / "parameter_domain.json"
MAX_CONFIG_BYTES = 32768
FIXED_CLOCK_PERIOD_NS = 15.0


class DomainError(ValueError):
    """A configuration cannot be represented by the fixed public domain."""


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise DomainError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise DomainError(f"non-finite JSON constant: {value}")


def strict_json_loads(payload: str | bytes) -> object:
    """Decode a bounded JSON document, rejecting duplicate keys and non-finite values."""
    if len(payload if isinstance(payload, bytes) else payload.encode("utf-8")) > MAX_CONFIG_BYTES:
        raise DomainError("JSON document exceeds the byte limit")
    try:
        return json.loads(payload, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DomainError("invalid JSON document") from exc


def load_domain(path: Path = DOMAIN_PATH) -> Domain:
    """Load grader-owned schema bytes; callers must not accept this path from candidates."""
    domain = strict_json_loads(path.read_bytes())
    if not isinstance(domain, dict) or domain.get("schema_version") != 1:
        raise DomainError("unsupported parameter domain")
    parameters = domain.get("parameters")
    if not isinstance(parameters, dict) or not parameters:
        raise DomainError("parameter domain is empty")
    for name, spec in parameters.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            raise DomainError("malformed parameter specification")
        if spec.get("type") not in {"boolean", "integer", "float"} or "default" not in spec:
            raise DomainError(f"unsupported parameter: {name}")
    return domain


def _canonical_value(name: str, value: object, spec: Mapping[str, object]) -> bool | int | float:
    kind = spec["type"]
    if kind == "boolean":
        if type(value) is not bool:
            raise DomainError(f"{name} requires a JSON boolean")
        return value
    if kind == "integer" and type(value) is not int:
        raise DomainError(f"{name} requires a JSON integer")
    if type(value) not in {int, float}:
        raise DomainError(f"{name} requires a finite number")
    if isinstance(value, float) and not math.isfinite(value):
        raise DomainError(f"{name} requires a finite number")
    number = Decimal(str(value))
    lower, upper, step = (Decimal(str(spec[key])) for key in ("min", "max", "step"))
    if not lower <= number <= upper:
        raise DomainError(f"{name} is outside [{lower}, {upper}]")
    if step <= 0 or upper < lower:
        raise DomainError(f"{name} has an invalid trusted domain")
    tick = ((number - lower) / step).quantize(Decimal(1), rounding=ROUND_HALF_EVEN)
    canonical = lower + tick * step
    if not lower <= canonical <= upper:
        raise DomainError(f"{name} cannot be represented on its lattice")
    return int(canonical) if kind == "integer" else float(canonical)


def canonicalize(config: Mapping[str, object], domain: Domain | None = None) -> Configuration:
    """Fill defaults, validate exact JSON types, and round floats to the public lattice.

    The returned values, not the original latent values, must be both hashed and executed.
    No cross-parameter inequalities are imposed; physically infeasible choices are EDA outcomes.
    """
    if not isinstance(config, Mapping) or any(not isinstance(key, str) for key in config):
        raise DomainError("configuration must be an object with string keys")
    fixed_domain = load_domain() if domain is None else domain
    parameters = fixed_domain["parameters"]
    if not isinstance(parameters, dict):
        raise DomainError("malformed trusted parameter domain")
    unknown = set(config) - set(parameters)
    if unknown:
        raise DomainError(f"unknown parameters: {', '.join(sorted(unknown))}")
    result: Configuration = {}
    for name, spec in sorted(parameters.items()):
        if not isinstance(spec, dict):
            raise DomainError(f"malformed trusted parameter: {name}")
        result[name] = _canonical_value(name, config.get(name, spec["default"]), spec)
    return result


def configuration_key(config: Mapping[str, object], domain: Domain | None = None) -> str:
    """Hash the canonical configuration together with the complete trusted domain."""
    fixed_domain = load_domain() if domain is None else domain
    document = {"domain": fixed_domain, "configuration": canonicalize(config, fixed_domain)}
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
