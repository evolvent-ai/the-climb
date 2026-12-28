#!/usr/bin/env python3
"""Fixed candidate boundary for the newline-delimited JSON policy protocol.

The adjacent configuration file is editable. This host is trusted task code and
must be distributed unchanged with both the environment and grader handout.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import sys
import traceback
from pathlib import Path
from typing import TextIO


APP_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = APP_DIR / "config.yaml"
MAX_CONFIG_BYTES = 200_000
_MAX_ERROR_SUMMARY_CHARS = 4_000


class InterfaceError(ValueError):
    """Raised when the editable candidate interface configuration is invalid."""


def _exception_summary(exc: BaseException) -> str:
    """Return a bounded exception summary, even for hostile exception objects."""
    try:
        try:
            type_name = type(exc).__name__
            if not isinstance(type_name, str) or not type_name:
                type_name = "BaseException"
        except BaseException:
            type_name = "BaseException"

        try:
            message = str(exc)
        except BaseException:
            message = "<exception message unavailable>"
        if not isinstance(message, str):
            message = "<exception message unavailable>"

        summary = type_name + ": " + message
        if len(summary) > _MAX_ERROR_SUMMARY_CHARS:
            summary = summary[: _MAX_ERROR_SUMMARY_CHARS - 3] + "..."
        return summary
    except BaseException:
        return "BaseException: <exception summary unavailable>"


def _report_exception(exc: BaseException) -> None:
    """Best-effort traceback reporting that cannot break the RPC response path."""
    try:
        traceback.print_exception(
            type(exc), exc, exc.__traceback__, file=sys.stderr
        )
    except BaseException:
        try:
            sys.stderr.write(
                "candidate interface error: " + _exception_summary(exc) + "\n"
            )
        except BaseException:
            pass


def _encode_error_response(exc: BaseException) -> str:
    """Encode an RPC error without allowing error rendering to escape."""
    try:
        return json.dumps(
            {"ok": False, "error": _exception_summary(exc)},
            separators=(",", ":"),
            allow_nan=False,
        )
    except BaseException:
        return '{"ok":false,"error":"BaseException: exception reporting failed"}'


def load_config(path: str | Path) -> dict:
    """Load a small UTF-8 YAML mapping from *path*."""
    config_path = Path(path)
    if not config_path.is_file():
        raise InterfaceError(f"config is not a file: {config_path}")

    try:
        size = config_path.stat().st_size
    except OSError as exc:
        raise InterfaceError(f"could not inspect config {config_path}: {exc}") from exc
    if size > MAX_CONFIG_BYTES:
        raise InterfaceError(
            f"config exceeds {MAX_CONFIG_BYTES} bytes: {config_path}"
        )

    try:
        data = config_path.read_bytes()
    except OSError as exc:
        raise InterfaceError(f"could not read config {config_path}: {exc}") from exc
    if len(data) > MAX_CONFIG_BYTES:
        raise InterfaceError(
            f"config exceeds {MAX_CONFIG_BYTES} bytes: {config_path}"
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InterfaceError(f"config is not valid UTF-8: {config_path}") from exc

    import yaml

    try:
        config = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise InterfaceError(f"malformed YAML in config {config_path}: {exc}") from exc
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise InterfaceError("config root must be a mapping")
    return config


def load_policy(config_path: str | Path):
    """Import candidate modules and configure each with an independent copy."""
    config = load_config(config_path)
    app_dir = str(APP_DIR)
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)

    policy = importlib.import_module("candidate.policy")
    unravelling = importlib.import_module("candidate.unravelling_policy")
    estimator = importlib.import_module("candidate.estimator_policy")

    for module in (policy, unravelling, estimator):
        if not hasattr(module, "configure"):
            continue
        configure = module.configure
        if not callable(configure):
            raise InterfaceError(f"{module.__name__}.configure must be callable")
        configure(copy.deepcopy(config))

    required_callbacks = (
        (policy, ("plan_macro", "choose_updater")),
        (unravelling, ("choose_unravelling",)),
        (estimator, ("choose_estimator",)),
    )
    for module, names in required_callbacks:
        for name in names:
            full_name = f"{module.__name__}.{name}"
            if not hasattr(module, name):
                raise InterfaceError(f"missing required callback: {full_name}")
            if not callable(getattr(module, name)):
                raise InterfaceError(
                    f"required callback {full_name} must be callable"
                )

    return policy, unravelling, estimator


def serve(
    policy,
    unravelling,
    estimator,
    *,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> None:
    """Serve one JSON response for each non-empty JSON request line."""
    if input_stream is None:
        input_stream = sys.stdin
    if output_stream is None:
        output_stream = sys.stdout

    handlers = {
        "caps": lambda _arg: {
            "want_schmidt": bool(
                getattr(policy, "WANT_SWEEP_SCHMIDT", False)
            )
        },
        "macro_plans": lambda arg: [policy.plan_macro(ctx) for ctx in arg],
        "updater": lambda arg: policy.choose_updater(arg),
        "unravelling": lambda arg: [
            unravelling.choose_unravelling(stats) for stats in arg
        ],
        "estimator": lambda arg: estimator.choose_estimator(arg),
    }

    for line in input_stream:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
            handler = handlers[message["op"]]
            value = handler(message.get("arg"))
            encoded = json.dumps(
                {"ok": True, "value": value},
                separators=(",", ":"),
                allow_nan=False,
            )
        except BaseException as exc:
            _report_exception(exc)
            encoded = _encode_error_response(exc)
        output_stream.write(encoded + "\n")
        output_stream.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    try:
        modules = load_policy(args.config)
    except BaseException as exc:
        _report_exception(exc)
        if not args.check:
            sys.stdout.write(
                json.dumps(
                    {
                        "ok": False,
                        "error": "candidate interface failed to load",
                    },
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
            sys.stdout.flush()
        return 2

    if args.check:
        sys.stderr.write(f"candidate interface loaded config: {args.config}\n")
        return 0

    serve(*modules)
    return 0


if __name__ == "__main__":
    sys.exit(main())
