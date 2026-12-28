"""Verify Flow's current installed identity and its original physical measurement."""

import hashlib
import json
import re

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _measurement(receipt: object, settings: dict) -> None:
    if (not isinstance(receipt, dict) or receipt.get("schema_version") != 1
            or receipt.get("kind") != "physical_default_measurement"
            or receipt.get("qualified") is not True):
        raise ValueError("Flow requires a qualified physical default measurement")
    if receipt.get("metrics") != settings.get("baseline"):
        raise ValueError("runtime receipt metrics differ from the configured baseline")


def _verified_runtime(receipt: dict) -> dict:
    runtime = receipt.get("runtime_identity", {})
    if not isinstance(runtime, dict):
        raise ValueError("runtime identity must be a JSON object")
    before = runtime.get("before")
    if (not isinstance(before, dict) or before.get("schema_version") != 1
            or before.get("status") != "verified" or runtime.get("after") != before):
        raise ValueError("runtime receipt must have verified stable before/after identities")
    if not isinstance(before.get("tools_sha256"), dict) or not before["tools_sha256"]:
        raise ValueError("runtime receipt must identify its installed tools")
    return runtime


def baseline_binding_identity(
    configuration: bytes,
    binding: bytes,
    *,
    original_receipt_sha256: str,
) -> dict[str, str]:
    """Check source bindings against the selected immutable original-receipt pin.

    This validates recorded identities; actual original bytes and the installed
    manifest require ``baseline_runtime_identity`` in the managed image gate.
    """
    settings = json.loads(configuration)
    if (not isinstance(settings, dict) or settings.get("schema_version") != 1
            or settings.get("measurement_ready") is not True):
        raise ValueError("Flow runtime identity requires its measured baseline protocol")
    binding_sha256 = hashlib.sha256(binding).hexdigest()
    if binding_sha256 != settings.get("baseline_receipt_sha256"):
        raise ValueError("baseline receipt bytes differ from the configuration pin")
    bound = json.loads(binding)
    if not isinstance(bound, dict):
        raise ValueError("baseline receipt must be a JSON object")
    provenance = bound.get("identity_rebinding")
    if not isinstance(original_receipt_sha256, str) or not _SHA256.fullmatch(original_receipt_sha256):
        raise ValueError("original runtime receipt identity must be a SHA256 digest")
    if settings.get("baseline_receipt") == "default_measurement.json":
        if provenance is not None:
            raise ValueError("direct original measurement must not declare an identity rebinding")
        expected_original_sha256 = binding_sha256
    elif isinstance(provenance, dict):
        expected_original_sha256 = provenance.get("original_sha256")
    else:
        raise ValueError("bound runtime receipt requires its original measurement identity")
    if original_receipt_sha256 != expected_original_sha256:
        raise ValueError("original runtime receipt bytes differ from the binding pin")
    _measurement(bound, settings)
    before = _verified_runtime(bound)["before"]
    if bound.get("runtime_rebinding") is not None:
        raise ValueError("runtime receipt must bind its measured installed identity")
    manifest_sha256 = before.get("toolchain_manifest_sha256")
    physical_sha256 = bound.get("physical_evaluator_sha256")
    if any(not isinstance(value, str) or not _SHA256.fullmatch(value)
           for value in (manifest_sha256, physical_sha256)):
        raise ValueError("installed manifest and bound physical identities must be SHA256 digests")
    if bound.get("toolchain_manifest_sha256") != manifest_sha256:
        raise ValueError("runtime receipt manifest identities disagree")
    return {
        "installed_manifest_sha256": manifest_sha256,
        "bound_physical_evaluator_sha256": physical_sha256,
        "original_runtime_receipt_sha256": original_receipt_sha256,
    }


def baseline_runtime_identity(
    configuration: bytes,
    binding: bytes,
    original_receipt: bytes,
    *,
    installed_manifest: bytes | None = None,
) -> dict[str, str]:
    """Verify actual original bytes and the measured installed Flow identity."""
    identity = baseline_binding_identity(
        configuration, binding,
        original_receipt_sha256=hashlib.sha256(original_receipt).hexdigest(),
    )
    settings, bound, original = map(json.loads, (configuration, binding, original_receipt))
    _measurement(original, settings)
    runtime = _verified_runtime(original)
    if bound.get("runtime_identity") != runtime:
        raise ValueError("binding runtime identity differs from the original runtime receipt")
    before = runtime["before"]
    manifest_sha256 = identity["installed_manifest_sha256"]
    if original.get("toolchain_manifest_sha256") != before.get("toolchain_manifest_sha256"):
        raise ValueError("runtime receipt manifest identities disagree")
    if installed_manifest is not None:
        if hashlib.sha256(installed_manifest).hexdigest() != manifest_sha256:
            raise ValueError("installed manifest differs from the verified runtime attestation")
        tools = json.loads(installed_manifest)["tools"]
        if any(tools[name]["sha256"] != digest
               for name, digest in before["tools_sha256"].items()):
            raise ValueError("installed tool hashes differ from the verified runtime attestation")
    return identity
