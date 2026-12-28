#!/usr/bin/env python3
"""Use all four devices in one lane for fixed-denominator direct sampling."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


LEGACY_SCHEMA = "hundred_climbs.crystalgen_sun.l3_sharded_generation.v1"
SCHEMA = "hundred_climbs.crystalgen_sun.l3_sharded_generation.v2"
CHILD_SCHEMA = "hundred_climbs.crystalgen_sun.l3_direct_generation.v1"
SHARD_SEED_STRIDE = 104_729
REQUIRED_DIRECT_CONTRACT = {
    "one_trajectory_per_request": True,
    "fixed_requested_denominator": True,
    "resampling": False,
    "backfill": False,
    "candidate_pool": False,
    "post_sampling_ranking": False,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant is forbidden: {value}")

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle, parse_constant=reject_constant)


def _safe_sha256(path: Path) -> str | None:
    try:
        if not path.is_file() or path.is_symlink():
            return None
        return _sha256(path)
    except OSError:
        return None


def _serialized_site_count(structure: Any, *, where: str) -> int:
    if not isinstance(structure, dict):
        raise ValueError(f"{where} is not a serialized structure")
    sites = structure.get("sites")
    if not isinstance(sites, list) or not sites:
        raise ValueError(f"{where} has no non-empty sites list")
    return len(sites)


def _validate_shard_output(
    *,
    job: dict[str, Any],
    returncode: int | None,
    expected_candidate: str | None,
) -> tuple[
    dict[str, Any],
    list[Any],
    list[dict[str, Any]],
    str,
    dict[str, Any],
]:
    if returncode != 0:
        raise ValueError(f"generator exit code {returncode}")
    shard_dir = Path(job["output_dir"])
    manifest_path = shard_dir / "manifest.json"
    structures_path = shard_dir / "structures.json"
    for path, label in (
        (manifest_path, "manifest"),
        (structures_path, "structures"),
    ):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"shard {label} is missing or not a regular file")
    try:
        shard_manifest = _load_json(manifest_path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"shard manifest JSON is corrupt: {exc}") from exc
    try:
        shard_structures = _load_json(structures_path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"shard structures JSON is corrupt: {exc}") from exc
    if not isinstance(shard_manifest, dict):
        raise ValueError("shard manifest is not a JSON object")
    if shard_manifest.get("schema") != CHILD_SCHEMA:
        raise ValueError("shard manifest has the wrong schema")

    requested = job["n_requested"]
    if (
        type(shard_manifest.get("seed")) is not int
        or shard_manifest["seed"] != job["seed"]
    ):
        raise ValueError("shard manifest has the wrong seed")
    if (
        type(shard_manifest.get("n_requested")) is not int
        or shard_manifest["n_requested"] != requested
        or type(shard_manifest.get("n_manifest_records")) is not int
        or shard_manifest["n_manifest_records"] != requested
    ):
        raise ValueError("shard manifest changed its fixed denominator")

    candidate = shard_manifest.get("candidate")
    if not isinstance(candidate, str) or not candidate:
        raise ValueError("shard manifest has no candidate identity")
    if expected_candidate is not None and candidate != expected_candidate:
        raise ValueError("shard restored a different candidate")
    from crystalgen_l3.generate_candidate import (
        validate_element_mask_evidence,
        validate_orbdiff_generation_evidence,
        validate_train_atom_count_prior_evidence,
    )
    from crystalgen_l3.train_candidate import CANDIDATES

    candidate_definition = CANDIDATES.get(candidate)
    if candidate_definition is None:
        raise ValueError("shard restored an unregistered candidate")
    candidate_family = shard_manifest.get("candidate_family")
    if (
        candidate_family is not None
        and candidate_family != candidate_definition["family"]
    ):
        raise ValueError("shard candidate family disagrees with registration")
    model_evidence = shard_manifest.get("model")
    if not isinstance(model_evidence, dict):
        raise ValueError("shard manifest has no model evidence")
    training_config_sha256 = model_evidence.get(
        "candidate_config_sha256"
    )
    validate_element_mask_evidence(
        model_evidence.get("element_mask_policy"),
        candidate_definition,
        expected_training_config_sha256=training_config_sha256,
    )
    validate_orbdiff_generation_evidence(
        model_evidence.get("orbdiff_training_only"),
        candidate_definition,
        expected_training_config_sha256=training_config_sha256,
        sampling_evidence=shard_manifest.get("sampling"),
    )
    if (
        candidate_definition.get("family")
        == "mattergen_fixedn_periodic_hierhead"
    ):
        from crystalgen_l3.mirage import (
            validate_hierarchical_head_generation_evidence,
        )

        validate_hierarchical_head_generation_evidence(
            model_evidence.get("hierarchical_head"),
            hidden_dim=512,
            expect_distributed_training=True,
        )
        if shard_manifest.get("mirage_decode") is not None:
            raise ValueError(
                "hierarchical fixed-N shard fabricated Mirage decode metadata"
            )
    elif model_evidence.get("hierarchical_head") is not None:
        raise ValueError(
            "non-hierarchical shard fabricated hierarchical evidence"
        )

    if not isinstance(shard_structures, list) or len(shard_structures) != requested:
        raise ValueError("shard structures changed its fixed denominator")
    structures_info = shard_manifest.get("structures_file")
    if not isinstance(structures_info, dict):
        raise ValueError("shard manifest has no structures-file seal")
    if (
        structures_info.get("path") != "structures.json"
        or type(structures_info.get("record_count")) is not int
        or structures_info["record_count"] != requested
        or "failure_placeholder" not in structures_info
        or structures_info["failure_placeholder"] is not None
    ):
        raise ValueError("shard structures-file contract is invalid")
    observed_structures_sha256 = _sha256(structures_path)
    if structures_info.get("sha256") != observed_structures_sha256:
        raise ValueError("shard structures SHA-256 does not match")

    shard_requests = shard_manifest.get("requests")
    if not isinstance(shard_requests, list) or len(shard_requests) != requested:
        raise ValueError("shard requests changed its fixed denominator")
    direct_contract = shard_manifest.get("direct_sampling_contract")
    if not isinstance(direct_contract, dict):
        raise ValueError("shard has no direct-sampling contract")
    for field, expected in REQUIRED_DIRECT_CONTRACT.items():
        if direct_contract.get(field) is not expected:
            raise ValueError(f"shard direct-sampling contract changed {field}")
    if (
        type(direct_contract.get("trajectories_attempted")) is not int
        or direct_contract["trajectories_attempted"] != requested
        or type(direct_contract.get("sampling_calls")) is not int
        or not 1 <= direct_contract["sampling_calls"] <= requested
    ):
        raise ValueError("shard direct-sampling attempt accounting is invalid")

    validated_requests: list[dict[str, Any]] = []
    local_mirage = (
        candidate_definition.get("slot_policy") == "local_slack_v1"
    )
    if local_mirage:
        from crystalgen_l3.mirage import local_mirage_slot_count

        if candidate_family != candidate_definition["family"]:
            raise ValueError(
                "local Mirage shard omitted its candidate family"
            )
        decode_policy = shard_manifest.get("mirage_decode")
        expected_decode_policy = {
            "slot_policy": "local_slack_v1",
            "max_slots": int(candidate_definition["max_slots"]),
            "slack": int(candidate_definition["slack"]),
            "slot_formula": "min(max_slots,hint+slack)",
            "atom_count_input_role": "lattice_num_atoms_hint_only",
            "null_atom": 0,
            "mask_atom": 101,
            "null_removal": "deterministic_preserve_slot_order",
            "all_null_policy": "invalid_placeholder",
            "residual_mask_policy": "invalid_placeholder",
            "wrong_slot_count_policy": "invalid_placeholder",
        }
        if decode_policy != expected_decode_policy:
            raise ValueError("local Mirage shard changed its decode policy")
        prior = shard_manifest.get("train_atom_count_prior")
        try:
            validate_train_atom_count_prior_evidence(prior)
        except ValueError as exc:
            raise ValueError(
                f"local Mirage hint prior is invalid: {exc}"
            ) from exc
    for index, (structure, request) in enumerate(
        zip(shard_structures, shard_requests)
    ):
        if not isinstance(request, dict):
            raise ValueError(f"shard request {index} is not an object")
        if (
            type(request.get("request_index")) is not int
            or request["request_index"] != index
            or type(request.get("structure_index")) is not int
            or request["structure_index"] != index
            or request.get("request_id")
            != f"seed-{job['seed']}-request-{index:06d}"
        ):
            raise ValueError(f"shard request {index} has the wrong identity")
        status = request.get("status")
        failure = request.get("failure")
        if status == "generated":
            if failure is not None or structure is None:
                raise ValueError(
                    f"shard request {index} has inconsistent generated status"
                )
        elif status in {"invalid", "generation_failed"}:
            if not isinstance(failure, str) or not failure or structure is not None:
                raise ValueError(
                    f"shard request {index} has inconsistent failure status"
                )
        else:
            raise ValueError(f"shard request {index} has an unknown status")
        if local_mirage:
            hint = request.get("lattice_num_atoms_hint")
            slot_count = request.get("tensor_slot_count")
            decoded = request.get("decoded_num_atoms")
            if type(hint) is not int or not 1 <= hint <= 20:
                raise ValueError(
                    f"local Mirage request {index} has an invalid hint"
                )
            expected_slots = local_mirage_slot_count(
                hint,
                max_slots=int(candidate_definition["max_slots"]),
                slack=int(candidate_definition["slack"]),
            )
            if type(slot_count) is not int or slot_count != expected_slots:
                raise ValueError(
                    f"local Mirage request {index} changed its slot layout"
                )
            if status == "generated":
                if (
                    type(decoded) is not int
                    or not 1 <= decoded <= slot_count
                ):
                    raise ValueError(
                        f"local Mirage request {index} has an invalid decode count"
                    )
                if decoded != _serialized_site_count(
                    structure,
                    where=f"local Mirage structure {index}",
                ):
                    raise ValueError(
                        f"local Mirage request {index} decode count "
                        "differs from emitted site count"
                    )
            elif decoded is not None:
                raise ValueError(
                    f"failed local Mirage request {index} claims a decode count"
                )
        validated_requests.append(request)
    identity = {
        "candidate": candidate,
        "candidate_family": candidate_definition["family"],
        "train_atom_count_prior": shard_manifest.get(
            "train_atom_count_prior"
        ),
        "mirage_decode": shard_manifest.get("mirage_decode"),
        "model": model_evidence,
    }
    return (
        shard_manifest,
        shard_structures,
        validated_requests,
        candidate,
        identity,
    )


def _write_json(path: Path, payload: Any, *, compact: bool) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=None if compact else 2,
            separators=(",", ":") if compact else None,
            sort_keys=not compact,
            allow_nan=False,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _visible_devices() -> list[str]:
    rendered = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    devices = [item.strip() for item in rendered.split(",") if item.strip()]
    if len(devices) != 4 or len(set(devices)) != 4:
        raise RuntimeError(
            "sharded generation requires exactly four distinct visible devices"
        )
    return devices


def _split_counts(total: int, shards: int) -> list[int]:
    quotient, remainder = divmod(total, shards)
    return [
        quotient + (1 if index < remainder else 0)
        for index in range(shards)
    ]


def generate(args: argparse.Namespace) -> int:
    if not 4 <= args.n <= 10_000:
        raise ValueError("four-way sharded n must be in [4, 10000]")
    if not 0 <= args.seed < 2**31:
        raise ValueError("seed must be in [0, 2**31)")
    devices = _visible_devices()
    run_dir = Path(args.run).resolve()
    required_bundle_files = (
        run_dir / "research_receipt.json",
        run_dir / "config.yaml",
        run_dir / "checkpoints" / "last.ckpt",
    )
    missing_bundle = [
        str(path) for path in required_bundle_files if not path.is_file()
    ]
    if missing_bundle:
        raise FileNotFoundError(
            "sealed training bundle is incomplete: "
            + ", ".join(missing_bundle)
        )
    out_dir = Path(args.out).resolve()
    if out_dir.exists():
        raise FileExistsError(f"refusing to reuse output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    counts = _split_counts(args.n, len(devices))
    jobs: list[dict[str, Any]] = []
    processes: list[subprocess.Popen[Any]] = []
    logs = []
    generator = Path(__file__).resolve().with_name("generate_candidate.py")
    # The shard script lives inside the crystalgen_l3 package and is spawned
    # by path; give each shard the package parent on PYTHONPATH so its
    # ``crystalgen_l3.*`` imports resolve.
    package_parent = str(Path(__file__).resolve().parents[1])
    for shard_index, (device, count) in enumerate(zip(devices, counts)):
        shard_dir = out_dir / f"shard-{shard_index:02d}"
        shard_seed = (
            args.seed + SHARD_SEED_STRIDE * shard_index
        ) % (2**31)
        log_path = out_dir / f"shard-{shard_index:02d}.log"
        log = log_path.open("x", encoding="utf-8", buffering=1)
        logs.append(log)
        command = [
            sys.executable,
            "-u",
            str(generator),
            "--run",
            str(run_dir),
            "--out",
            str(shard_dir),
            "--n",
            str(count),
            "--seed",
            str(shard_seed),
            "--batch-size",
            str(args.batch_size),
            "--mattergen-root",
            str(Path(args.mattergen_root).resolve()),
        ]
        if args.candidate is not None:
            command.extend(["--candidate", args.candidate])
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = device
        environment["OMP_NUM_THREADS"] = str(args.cpu_threads_per_shard)
        inherited_pythonpath = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = (
            package_parent
            if not inherited_pythonpath
            else os.pathsep.join((package_parent, inherited_pythonpath))
        )
        process = subprocess.Popen(
            command,
            # The sealed operator may be materialized directly under /tmp;
            # use the overlay root that contains this package instead of
            # assuming repo depth.
            cwd=package_parent,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        processes.append(process)
        jobs.append(
            {
                "shard_index": shard_index,
                "physical_device_token": device,
                "n_requested": count,
                "seed": shard_seed,
                "output_dir": str(shard_dir),
                "log": str(log_path),
                "command": command,
            }
        )

    for process in processes:
        process.wait()
    for log in logs:
        log.close()

    structures: list[Any] = []
    requests: list[dict[str, Any]] = []
    shard_receipts: list[dict[str, Any]] = []
    global_index = 0
    candidate_name: str | None = None
    generation_identity: dict[str, Any] | None = None
    for job, process in zip(jobs, processes):
        shard_dir = Path(job["output_dir"])
        manifest_path = shard_dir / "manifest.json"
        structures_path = shard_dir / "structures.json"
        shard_ok = False
        validation_error: str | None = None
        shard_structures: list[Any] = []
        shard_requests: list[dict[str, Any]] = []
        try:
            (
                _shard_manifest,
                shard_structures,
                shard_requests,
                observed_candidate,
                observed_identity,
            ) = _validate_shard_output(
                job=job,
                returncode=process.returncode,
                expected_candidate=args.candidate or candidate_name,
            )
            if candidate_name is None:
                candidate_name = observed_candidate
            if generation_identity is None:
                generation_identity = observed_identity
            elif observed_identity != generation_identity:
                raise ValueError(
                    "shards disagree on prior, policy, or model identity"
                )
            shard_ok = True
        except Exception as exc:
            validation_error = f"{type(exc).__name__}: {exc}"[:500]
        if shard_ok:
            for structure, request in zip(
                shard_structures, shard_requests
            ):
                record = dict(request)
                record["shard_index"] = job["shard_index"]
                record["shard_request_index"] = record.get("request_index")
                record["request_index"] = global_index
                record["structure_index"] = global_index
                record["request_id"] = (
                    f"seed-{args.seed}-request-{global_index:06d}"
                )
                structures.append(structure)
                requests.append(record)
                global_index += 1
        else:
            for shard_request_index in range(job["n_requested"]):
                structures.append(None)
                requests.append(
                    {
                        "request_index": global_index,
                        "request_id": (
                            f"seed-{args.seed}-request-{global_index:06d}"
                        ),
                        "structure_index": global_index,
                        "shard_index": job["shard_index"],
                        "shard_request_index": shard_request_index,
                        "status": "generation_failed",
                        "failure": "shard_process_failed",
                        "failure_detail": validation_error,
                    }
                )
                global_index += 1
        shard_receipts.append(
            {
                **job,
                "exit_code": process.returncode,
                "output_valid": shard_ok,
                "validation_error": validation_error,
                "manifest_sha256": _safe_sha256(manifest_path),
                "structures_sha256": _safe_sha256(structures_path),
            }
        )

    if len(structures) != args.n or len(requests) != args.n:
        raise RuntimeError("sharded merge changed the fixed denominator")
    structures_path = out_dir / "structures.json"
    _write_json(structures_path, structures, compact=True)
    failed = sum(structure is None for structure in structures)
    manifest = {
        "schema": SCHEMA,
        "candidate": candidate_name or args.candidate,
        "candidate_family": (
            None
            if generation_identity is None
            else generation_identity["candidate_family"]
        ),
        "seed": args.seed,
        "n_requested": args.n,
        "n_returned": args.n,
        "failed": failed,
        "structures_file": {
            "path": "structures.json",
            "sha256": _sha256(structures_path),
            "record_count": len(structures),
            "failure_placeholder": None,
        },
        "requests": requests,
        "train_atom_count_prior": (
            None
            if generation_identity is None
            else generation_identity["train_atom_count_prior"]
        ),
        "mirage_decode": (
            None
            if generation_identity is None
            else generation_identity["mirage_decode"]
        ),
        "model": (
            None
            if generation_identity is None
            else generation_identity["model"]
        ),
        "shards": shard_receipts,
        "direct_sampling_contract": {
            "one_trajectory_per_request": True,
            "fixed_requested_denominator": True,
            "resampling": False,
            "backfill": False,
            "candidate_pool": False,
            "post_sampling_ranking": False,
            "parallel_shards": 4,
            "shard_seed_derivation": (
                f"(base_seed + {SHARD_SEED_STRIDE} * shard_index) mod 2^31"
            ),
        },
    }
    _write_json(out_dir / "manifest.json", manifest, compact=False)
    print(
        f"merged {args.n} fixed direct requests from four shards; "
        f"failed={failed}",
        flush=True,
    )
    failed_shards = [
        item["shard_index"]
        for item in shard_receipts
        if not item["output_valid"]
    ]
    if failed_shards:
        print(
            "infrastructure failure in generation shards: "
            + ", ".join(str(index) for index in failed_shards),
            file=sys.stderr,
            flush=True,
        )
        return 2
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", required=True, type=int)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--candidate")
    parser.add_argument(
        "--mattergen-root", default="/tmp/mattergen-mp20-official"
    )
    parser.add_argument("--cpu-threads-per-shard", default=8, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(generate(parse_args()))
