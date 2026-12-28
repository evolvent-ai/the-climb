"""Carry the same router configuration into physical and system wrappers.

This is build wiring, not the final candidate submission/validation boundary.
The fixed payload width, route configuration and topology remain QC inputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re

METHODS = {
    "multiplane": ("Phys", "VcNaive"),
    "naive": ("Vc", "VcNaive"),
    "preemptive": ("Vc", "VcPreemptValid"),
}

BUILD_MODES = (*METHODS, "candidate")
VC_NAMES = {"VcNaive": "naive", "VcCredit": "credit", "VcPreemptValid": "preempt"}
DECLARATIONS = {
    "in_fifo_depth": r"(localparam\s+int\s+unsigned\s+InFifoDepth\s*=\s*)([0-9]+)(\s*;)",
    "out_fifo_depth": r"(localparam\s+int\s+unsigned\s+OutFifoDepth\s*=\s*)([0-9]+)(\s*;)",
    "wide_rw_decouple": r"(localparam\s+floo_pkg::wide_rw_decouple_e\s+WideRwDecouple\s*=\s*floo_pkg::)(\w+)(\s*;)",
    "vc_impl": r"(localparam\s+floo_pkg::vc_impl_e\s+VcImpl\s*=\s*floo_pkg::)(\w+)(\s*;)",
}


def declarations(text: str) -> dict[str, re.Match]:
    # Keep offsets stable while excluding comments and strings. A commented
    # example must never select a different configuration for one frontend.
    ignored = r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"'
    code = re.sub(ignored, lambda match: re.sub(r'[^\n]', ' ', match.group()), text)
    result = {}
    for field, pattern in DECLARATIONS.items():
        matches = list(re.finditer(pattern, code))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one literal configuration declaration: {field}")
        result[field] = matches[0]
    return result


@dataclass(frozen=True)
class ImplementationConfig:
    in_fifo_depth: int
    out_fifo_depth: int
    wide_rw_decouple: str
    vc_impl: str

    def __post_init__(self) -> None:
        if (self.wide_rw_decouple not in {"Phys", "Vc", "None"}
                or self.vc_impl not in VC_NAMES):
            raise ValueError("Unknown FlooNoC interface configuration")
        if self.wide_rw_decouple == "None" and self.vc_impl == "VcCredit":
            raise ValueError("WideRwDecouple=None with VcImpl=VcCredit is unsupported: "
                             "the frozen scalar links have no credit fields")
        if any(type(depth) is not int or not 0 <= depth < 2**32
               for depth in (self.in_fifo_depth, self.out_fifo_depth)):
            raise ValueError("Router FIFO depths must fit unsigned SystemVerilog int")

    @property
    def virtual_channels(self) -> int:
        return 1 if self.wide_rw_decouple == "None" else 2

    @property
    def physical_channels(self) -> int:
        return 2 if self.wide_rw_decouple == "Phys" else 1


def select_config(method: str, source: Path | None = None) -> ImplementationConfig:
    if method in METHODS:
        decouple, vc = METHODS[method]
        return ImplementationConfig(2, 2, decouple, vc)
    if method != "candidate" or source is None:
        raise ValueError("Candidate configuration requires the captured synthesis parameter package")
    return parse_config(source.read_text())


def parse_config(text: str) -> ImplementationConfig:
    """Read the four submitted implementation choices from captured bytes."""
    values = {}
    for field, match in declarations(text).items():
        value = match.group(2)
        values[field] = int(value) if field.endswith("_depth") else value
    return ImplementationConfig(**values)


def configure_synth_package(text: str, config: ImplementationConfig) -> str:
    values = asdict(config)
    edits = [(match.start(2), match.end(2), str(values[field]))
             for field, match in declarations(text).items()]
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    return text


def configure_system_router(text: str, config: ImplementationConfig) -> str:
    """Change the original router parameters, preserving unrelated tile FIFOs."""
    for name, value in (("InFifoDepth", config.in_fifo_depth),
                        ("OutFifoDepth", config.out_fifo_depth)):
        pattern = rf"(\.{name}\s*\(\s*)2(\s*\))"
        text, count = re.subn(pattern,
                             lambda match: match.group(1) + str(value) + match.group(2), text)
        if count != 1:
            raise ValueError(f"Unexpected original system router parameter: {name}")
    if config.wide_rw_decouple == "None":
        # FlooGen emits scalar payloads without virtual channels. Preserve the
        # fixed tile assertions and their diagnostics, selecting the same flit.
        text = re.sub(r"(\.(?:req|rsp|wide))\[0\](?=\.)", r"\1", text)
    return text
