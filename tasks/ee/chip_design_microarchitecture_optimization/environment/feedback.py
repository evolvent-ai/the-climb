#!/usr/bin/python3 -I
"""loop-test [submit|status|cancel|drain]

Submit evaluates the current RTL and prints the task's flat aggregate JSON.
Status, cancel and drain use the standard loop-test control interface.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys


FAILURES = ("none", "build", "correctness", "physical", "timeout")
AXES = ("area", "delay", "link", "raw_delay_ps")
RANGES = tuple(f"{axis}_{end}" for axis in AXES for end in ("min", "max"))
FIELDS = {"score", "testbench_ok", "physical_ok", "failure_class", "valid_points",
          "cycle_ratio_geomean", "wall_time_s", "peak_memory_gib", *RANGES}


def finite(value: object, *, positive: bool = False) -> bool:
    return (type(value) in (int, float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0))


def validate_feedback(feedback: dict) -> None:
    if not isinstance(feedback, dict) or set(feedback) != FIELDS:
        raise ValueError("Unexpected NoC feedback fields")
    if (type(feedback["testbench_ok"]) is not bool or type(feedback["physical_ok"]) is not bool
            or type(feedback["valid_points"]) is not int or not 0 <= feedback["valid_points"] <= 5
            or feedback["failure_class"] not in FAILURES):
        raise ValueError("Invalid NoC feedback status")
    if (not finite(feedback["score"]) or feedback["score"] > 27
            or not finite(feedback["wall_time_s"]) or not finite(feedback["peak_memory_gib"])):
        raise ValueError("Invalid NoC feedback measurement")
    if feedback["testbench_ok"]:
        if not finite(feedback["cycle_ratio_geomean"], positive=True):
            raise ValueError("Passed tests require positive cycle_ratio_geomean")
    elif feedback["cycle_ratio_geomean"] is not None:
        raise ValueError("Failed tests require null cycle_ratio_geomean")
    valid = feedback["valid_points"] > 0
    if feedback["physical_ok"] != valid:
        raise ValueError("Inconsistent physical status")
    if valid:
        if not feedback["testbench_ok"] or feedback["failure_class"] != "none":
            raise ValueError("A physical point requires passed original tests")
        if any(not finite(feedback[name], positive=True) for name in RANGES):
            raise ValueError("Valid points require positive normalized ranges")
        if any(feedback[f"{axis}_min"] > feedback[f"{axis}_max"] for axis in AXES):
            raise ValueError("Inverted normalized range")
    else:
        failures = {"physical", "timeout"} if feedback["testbench_ok"] else {"build", "correctness", "timeout"}
        if (feedback["score"] != 0 or feedback["failure_class"] not in failures
                or any(feedback[name] is not None for name in RANGES)):
            raise ValueError("Invalid points require zero score and null ranges")


def encode_feedback(feedback: dict) -> dict:
    """Only the existing aggregate fields cross the root daemon boundary."""
    validate_feedback(feedback)
    numbers = {name: value for name, value in feedback.items()
               if name not in {"testbench_ok", "physical_ok", "failure_class"} and value is not None}
    numbers.update(testbench_ok=int(feedback["testbench_ok"]), physical_ok=int(feedback["physical_ok"]),
                   failure_code=FAILURES.index(feedback["failure_class"]))
    return {"scores": numbers}


def decode_feedback(numbers: dict) -> dict:
    expected = FIELDS - {"failure_class"} | {"failure_code"}
    required = expected - set(RANGES) - {"cycle_ratio_geomean"}
    if (not isinstance(numbers, dict) or not set(numbers) <= expected
            or not required <= numbers.keys()):
        raise ValueError("Unexpected NoC transport fields")
    if (any(not finite(value) for value in numbers.values())
            or numbers["testbench_ok"] not in (0, 1) or numbers["physical_ok"] not in (0, 1)
            or numbers["failure_code"] not in range(len(FAILURES))
            or numbers["valid_points"] not in range(6)):
        raise ValueError("Invalid NoC transport values")
    feedback = {name: numbers.get(name) for name in FIELDS}
    feedback.update(testbench_ok=bool(numbers["testbench_ok"]), physical_ok=bool(numbers["physical_ok"]),
                    failure_class=FAILURES[int(numbers["failure_code"])],
                    valid_points=int(numbers["valid_points"]))
    validate_feedback(feedback)
    return feedback


def main(argv: list[str]) -> int:
    arguments = argv[1:]
    if any(arg in {"--help", "-h"} for arg in arguments):
        print(__doc__, file=sys.stderr)
        return 0
    # The installed original client owns socket requests, argument validation,
    # cancellation and drain deadlines. It is copied unchanged by the image.
    client = Path(__file__).resolve().parent / "infra_loop_test.py"
    process = subprocess.run([sys.executable, "-I", str(client), *arguments],
                             stdout=subprocess.PIPE, text=True)
    if process.returncode != 0 or (arguments and arguments[0] != "submit"):
        print(process.stdout, end="")
        return process.returncode
    try:
        response = json.loads(process.stdout)
        if not isinstance(response, dict) or response.get("ok") is not True:
            raise ValueError("The feedback service did not complete the submission")
        feedback = decode_feedback(response["scores"])
    except (ValueError, KeyError, TypeError) as error:
        print(f"loop-test: malformed NoC feedback: {error}", file=sys.stderr)
        return 1
    print(json.dumps(feedback, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
