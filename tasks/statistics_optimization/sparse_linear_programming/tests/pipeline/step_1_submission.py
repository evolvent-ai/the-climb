"""Canonical pipeline name for the source validation and jailed build stage."""

from .step_1_build import BuildResult, build_submission

__all__ = ["BuildResult", "build_submission"]
