"""Normalized mixed-parameter coordinates and fixed documentation provenance."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Literal, NotRequired, TypedDict

import torch
from torch import Tensor

ParameterValue = bool | int | float
Configuration = dict[str, ParameterValue]


class ParameterSpec(TypedDict):
    type: Literal["boolean", "integer", "float"]
    default: ParameterValue
    stage: str
    description: str
    min: NotRequired[float]
    max: NotRequired[float]
    step: NotRequired[float]


class DomainSpec(TypedDict):
    schema_version: int
    parameters: dict[str, ParameterSpec]


def json_digest(value: object) -> str:
    serialized = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(serialized.encode()).hexdigest()


@dataclass(frozen=True)
class Parameter:
    name: str
    kind: Literal["boolean", "integer", "float"]
    default: ParameterValue
    low: Decimal
    high: Decimal
    step: Decimal
    stage: str
    description: str

    def decode(self, coordinate: float) -> ParameterValue:
        coordinate = min(1.0, max(0.0, coordinate))
        if self.kind == "boolean":
            return bool(round(coordinate))
        raw = self.low + Decimal(str(coordinate)) * (self.high - self.low)
        steps = ((raw - self.low) / self.step).quantize(
            Decimal(1), rounding=ROUND_HALF_EVEN
        )
        quantized = min(self.high, max(self.low, self.low + steps * self.step))
        return int(quantized) if self.kind == "integer" else float(quantized)

    def encode(self, value: ParameterValue) -> float:
        if self.kind == "boolean":
            return float(value)
        return float((Decimal(str(value)) - self.low) / (self.high - self.low))


class Domain:
    def __init__(self, specification: DomainSpec):
        self.parameters = []
        stage_order = {
            name: index
            for index, name in enumerate(
                ("synthesis", "floorplan", "placement", "cts", "routing")
            )
        }
        for name, spec in specification["parameters"].items():
            if spec["type"] not in ("boolean", "integer", "float"):
                raise ValueError(f"Unsupported parameter type for {name}")
            if spec["stage"] not in stage_order:
                raise ValueError(f"Unknown flow stage for {name}")
            if not spec["description"].strip():
                raise ValueError(f"Missing fixed documentation for {name}")
            boolean = spec["type"] == "boolean"
            low = Decimal(0) if boolean else Decimal(str(spec["min"]))
            high = Decimal(1) if boolean else Decimal(str(spec["max"]))
            step = Decimal(1) if boolean else Decimal(str(spec["step"]))
            if high <= low or step <= 0:
                raise ValueError(f"Invalid parameter lattice for {name}")
            self.parameters.append(
                Parameter(
                    name,
                    spec["type"],
                    spec["default"],
                    low,
                    high,
                    step,
                    spec["stage"],
                    spec["description"],
                )
            )
        if not self.parameters:
            raise ValueError("The parameter domain is empty")
        self.stages = torch.tensor([stage_order[p.stage] for p in self.parameters])

    @property
    def names(self) -> list[str]:
        return [parameter.name for parameter in self.parameters]

    @property
    def contexts(self) -> list[dict[str, str]]:
        return [
            {"name": p.name, "stage": p.stage, "description": p.description}
            for p in self.parameters
        ]

    @property
    def parameter_specs(self) -> list[dict[str, object]]:
        """Bind the tuner's actual inputs, excluding unrelated flow metadata."""
        return [
            {
                "name": p.name,
                "type": p.kind,
                "min": float(p.low),
                "max": float(p.high),
                "step": float(p.step),
                "default": p.default,
                "stage": p.stage,
                "description": p.description,
            }
            for p in self.parameters
        ]

    @property
    def default(self) -> Configuration:
        return {parameter.name: parameter.default for parameter in self.parameters}

    def decode(self, values: Tensor) -> list[Configuration]:
        if (
            values.ndim != 2
            or values.shape[1] != len(self.parameters)
            or not torch.isfinite(values).all()
        ):
            raise ValueError("Invalid normalized parameter matrix")
        return [
            {p.name: p.decode(float(row[i])) for i, p in enumerate(self.parameters)}
            for row in values
        ]

    def encode(self, configurations: list[Configuration]) -> Tensor:
        values = [
            [p.encode(configuration[p.name]) for p in self.parameters]
            for configuration in configurations
        ]
        return torch.tensor(values, dtype=torch.float64).reshape(
            -1, len(self.parameters)
        )

    def sample(self, count: int, generator: torch.Generator) -> Tensor:
        relaxed = torch.rand(
            count, len(self.parameters), generator=generator, dtype=torch.float64
        )
        # Pretraining sees the same quantized legal lattice as EDA evaluations.
        return self.encode(self.decode(relaxed))
