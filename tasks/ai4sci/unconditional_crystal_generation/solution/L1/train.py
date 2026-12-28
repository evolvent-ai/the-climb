"""Owner-side clean-retraining entry for the mandatory CDVAE L1 rung.

The adapter validates and stages the canonical visible MP-20 train and
validation CSVs, checks the exact upstream source and four-CUDA-device
contract, then launches the PL2-compatible runtime in its own process group.
It packages only artifacts produced by this fresh random-initialized run.
Validation drives only the upstream learning-rate scheduler; the packaged
checkpoint is the first synchronized completed optimizer step at the two-hour
fit cutoff.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from interface import Trainer as _TrainerABC

# prepare() hands its staging receipt to train() through work_dir; it cannot
# use out_dir, which the verifier requires to be empty when training starts.
_PREP_EVIDENCE_FILE = "prepare_evidence.json"
_PREP_EVIDENCE_SCHEMA = "task.crystalgen_sun.l1_prepare_evidence.v1"


def _load_prep_evidence(work: Path) -> dict[str, Any]:
    path = work / _PREP_EVIDENCE_FILE
    if not path.is_file():
        raise ValueError(
            "L1 prepare evidence is missing: the prepare phase must run before "
            "train and must write to the same work_dir"
        )
    with path.open(encoding="utf-8") as handle:
        evidence = json.load(handle)
    if evidence.get("schema") != _PREP_EVIDENCE_SCHEMA:
        raise ValueError("L1 prepare evidence has an unexpected schema")
    if not isinstance(evidence.get("data_receipt"), dict):
        raise ValueError("L1 prepare evidence is missing data_receipt")
    return evidence

from cdvae_runtime import (
    BATCH_SIZE_PER_DEVICE,
    CDVAE_COMMIT,
    CDVAE_TREE_SHA256,
    CHECK_VAL_EVERY_N_EPOCH,
    FIT_BUDGET_SEC,
    FIT_CLOCK_BOUNDARY,
    FORMAL_DEVICES,
    GEMNET_SCALE_ARTIFACT,
    GEMNET_SCALE_COUNT,
    GEMNET_SCALE_POLICY,
    GLOBAL_BATCH_SIZE,
    MAX_RETRAIN_BUDGET_SEC,
    GPU_CONTRACT,
    MAX_EPOCHS,
    NONTRAINABLE_PARAMETER_COUNT,
    PACKAGING_RESERVE_SEC,
    RUNTIME_RESULT_SCHEMA,
    TEACHER_FORCING_MAX_EPOCH,
    TOTAL_PARAMETER_COUNT,
    TRAINING_RECEIPT_SCHEMA,
    TRAINABLE_PARAMETER_COUNT,
    reference_settings,
    require_four_cuda_devices,
    retrain_budget_sec,
    sha256_file,
    stage_visible_csvs,
    verify_cdvae_root,
)


_HERE = Path(__file__).resolve().parent
_RUNTIME = _HERE / "cdvae_runtime.py"
_RUNTIME_ARTIFACTS = (
    "checkpoint.ckpt",
    "hparams.yaml",
    "lattice_scaler.pt",
    "prop_scaler.pt",
    GEMNET_SCALE_ARTIFACT,
    "runtime_result.json",
)
_WORLD_SIZE = FORMAL_DEVICES
_EXPECTED_VALIDATION_COUNT = 9_047
_VALIDATION_AGGREGATION_POLICY = (
    "exact_disjoint_rank_stride_global_sample_weighted_sum_count_all_reduce"
)


def _json_constant_rejected(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _finite_positive_number(value: Any, field: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise RuntimeError(f"runtime result has invalid finite-positive {field}")
    return float(value)


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RuntimeError(f"runtime result has invalid positive {field}")
    return value


def _terminate_process_group(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)


def _run_runtime(
    *,
    cdvae_root: Path,
    csv_dir: Path,
    runtime_dir: Path,
    seed: int,
    wall_seconds: int,
    settings: Mapping[str, Any],
    log_path: Path,
) -> None:
    settings_path = runtime_dir.parent / "reference_settings.json"
    with settings_path.open("w", encoding="utf-8") as handle:
        json.dump(settings, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    runtime_dir.mkdir(parents=True, exist_ok=False)

    command = [
        sys.executable,
        str(_RUNTIME),
        "--cdvae-root",
        str(cdvae_root),
        "--train-csv",
        str(csv_dir / "train.csv"),
        "--val-csv",
        str(csv_dir / "val.csv"),
        "--out-dir",
        str(runtime_dir),
        "--settings",
        str(settings_path),
        "--seed",
        str(int(seed)),
        "--wall-seconds",
        str(int(wall_seconds)),
        "--devices",
        str(FORMAL_DEVICES),
        "--checkpoint-policy",
        "wall_clock_cutoff",
    ]
    pythonpath = os.pathsep.join((str(_HERE), str(cdvae_root)))
    env = dict(
        os.environ,
        PROJECT_ROOT=str(cdvae_root),
        HYDRA_JOBS=str(runtime_dir / "hydra_jobs"),
        WANDB_DIR=str(runtime_dir / "wandb"),
        WABDB_DIR=str(runtime_dir / "wandb"),  # spelling used by upstream config
        WANDB_MODE="disabled",
        WANDB_DISABLED="true",
        PYTHONPATH=pythonpath,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED=str(int(seed)),
        PYTORCH_JIT="0",
    )
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=cdvae_root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return_code = process.wait(timeout=int(wall_seconds) + 15)
        except subprocess.TimeoutExpired as exc:
            _terminate_process_group(process)
            raise RuntimeError("CDVAE runtime exceeded its reserved training wall") from exc
    if return_code != 0:
        raise RuntimeError(
            f"CDVAE runtime exited with status {return_code}; see {log_path}"
        )


def _validate_runtime_result(
    runtime_dir: Path,
    *,
    expected_gpu_names: list[str],
    maximum_runtime_budget_sec: int,
) -> dict[str, Any]:
    for name in _RUNTIME_ARTIFACTS:
        if not (runtime_dir / name).is_file():
            raise RuntimeError(f"CDVAE runtime did not produce required artifact {name}")
    with (runtime_dir / "runtime_result.json").open("r", encoding="utf-8") as handle:
        result = json.load(handle, parse_constant=_json_constant_rejected)
    required = {
        "schema": RUNTIME_RESULT_SCHEMA,
        "cdvae_commit": CDVAE_COMMIT,
        "random_initialization": True,
        "pretrained_weights_used": False,
        "structure_only": True,
        "property_labels_available": True,
        "property_labels_used": False,
        "conditioned_properties": [],
        "property": "scaled_lattice",
        "predict_property": False,
        "property_loss_weight": 0.0,
        "validation_role": "learning_rate_scheduler_only",
        "external_gemnet_scales_used": False,
        "gemnet_scale_policy": GEMNET_SCALE_POLICY,
        "gemnet_scale_count": GEMNET_SCALE_COUNT,
        "gemnet_scale_requires_grad": False,
        "gemnet_scale_artifact": GEMNET_SCALE_ARTIFACT,
        "gemnet_scale_json": {},
        "devices": FORMAL_DEVICES,
        "world_size": _WORLD_SIZE,
        "gpu_contract": GPU_CONTRACT,
        "batch_size_per_device": BATCH_SIZE_PER_DEVICE,
        "global_batch_size": GLOBAL_BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "teacher_forcing_max_epoch": TEACHER_FORCING_MAX_EPOCH,
        "check_val_every_n_epoch": CHECK_VAL_EVERY_N_EPOCH,
        "optimizer": "Adam",
        "learning_rate": 1.0e-3,
        "lr_scheduler_enabled": True,
        "lr_scheduler": "ReduceLROnPlateau",
        "validation_count": _EXPECTED_VALIDATION_COUNT,
        "validation_aggregation_policy": _VALIDATION_AGGREGATION_POLICY,
        "checkpoint_policy": "wall_clock_cutoff",
        "checkpoint_monitor": "wall_clock_cutoff",
        "fit_clock_boundary": FIT_CLOCK_BOUNDARY,
        "total_parameter_count": TOTAL_PARAMETER_COUNT,
        "trainable_parameter_count": TRAINABLE_PARAMETER_COUNT,
        "nontrainable_parameter_count": NONTRAINABLE_PARAMETER_COUNT,
        "external_graph_cache_used": False,
        "external_graph_cache_receipt_sha256": None,
        "graph_cache_policy": "build_from_staged_csv_inside_outer_budget",
    }
    for key, expected in required.items():
        if result.get(key) != expected:
            raise RuntimeError(
                f"runtime result violates L1 invariant {key}: "
                f"expected {expected!r}, observed {result.get(key)!r}"
            )
    if result.get("observed_gpu_names") != expected_gpu_names or any(
        not isinstance(name, str) or not name.strip() for name in expected_gpu_names
    ):
        raise RuntimeError("runtime result GPU names disagree with the outer CUDA check")
    runtime_budget = _positive_int(result.get("budget_sec"), "budget_sec")
    if (
        runtime_budget > int(maximum_runtime_budget_sec)
        or runtime_budget > MAX_RETRAIN_BUDGET_SEC
    ):
        raise RuntimeError("runtime result exceeds the reserved runtime budget")
    runtime_elapsed = _finite_positive_number(result.get("elapsed_sec"), "elapsed_sec")
    if runtime_elapsed > runtime_budget:
        raise RuntimeError("runtime result elapsed time exceeds its runtime budget")
    terminal_epoch = result.get("terminal_epoch")
    if (
        isinstance(terminal_epoch, bool)
        or not isinstance(terminal_epoch, int)
        or terminal_epoch < 0
    ):
        raise RuntimeError("runtime produced no terminal checkpoint epoch")
    _positive_int(result.get("terminal_global_step"), "terminal_global_step")
    _finite_positive_number(result.get("last_validation_loss"), "last_validation_loss")
    _finite_positive_number(result.get("final_learning_rate"), "final_learning_rate")
    cutoff_elapsed = _finite_positive_number(
        result.get("fit_elapsed_sec_at_cutoff"), "fit_elapsed_sec_at_cutoff"
    )
    # Recipe-or-wall: the runtime reports the fit window it actually enforced
    # (the owner recipe's 7,200 s on contract walls, less when the task wall
    # must also contain preprocessing and finalization).
    fit_wall = _finite_positive_number(result.get("fit_budget_sec"), "fit_budget_sec")
    if fit_wall > FIT_BUDGET_SEC:
        raise RuntimeError("runtime fit wall exceeds the owner recipe cutoff")
    if cutoff_elapsed < fit_wall or cutoff_elapsed > fit_wall + 60:
        raise RuntimeError("runtime did not stop at the first timely post-cutoff step")
    checkpoint_fit_elapsed = _finite_positive_number(
        result.get("checkpoint_saved_fit_elapsed_sec"),
        "checkpoint_saved_fit_elapsed_sec",
    )
    if (
        checkpoint_fit_elapsed < cutoff_elapsed
        or checkpoint_fit_elapsed > fit_wall + 300
    ):
        raise RuntimeError("runtime checkpoint save timing is inconsistent with the cutoff")
    checkpoint_elapsed = _finite_positive_number(
        result.get("checkpoint_saved_elapsed_sec"), "checkpoint_saved_elapsed_sec"
    )
    if checkpoint_elapsed > runtime_elapsed:
        raise RuntimeError("runtime checkpoint was recorded after runtime completion")
    return result


def _publish_training_manifest(
    *, output_root: Path, receipt: dict[str, Any], started: float, budget: int
) -> None:
    """Publish the receipt last and revoke it if the outer wall is crossed."""
    manifest_path = output_root / "l1_manifest.json"
    temporary_path = output_root / ".l1_manifest.json.tmp"
    if manifest_path.exists() or temporary_path.exists():
        raise ValueError("fresh L1 output already contains a training manifest")

    elapsed = time.monotonic() - started
    if not math.isfinite(elapsed) or elapsed <= 0.0 or elapsed > budget:
        raise RuntimeError("CDVAE reproduction exceeded its outer wall budget")
    payload = {**receipt, "elapsed_sec": round(elapsed, 3)}
    try:
        with temporary_path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if time.monotonic() - started > budget:
            raise RuntimeError("CDVAE reproduction exceeded its outer wall budget")
        os.replace(temporary_path, manifest_path)
        if time.monotonic() - started > budget:
            manifest_path.unlink(missing_ok=True)
            raise RuntimeError("CDVAE reproduction exceeded its outer wall budget")
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


class Trainer(_TrainerABC):
    def prepare(self, data_dir: str, work_dir: str) -> None:
        """Validate and stage the prescribed corpus as CDVAE-shaped CSVs.

        CDVAE builds its graph cache inside its own runtime, so that part
        cannot be hoisted here; corpus validation and staging can, and they no
        longer cost the training budget.
        """
        data_root = Path(data_dir).expanduser().resolve()
        work = Path(work_dir).expanduser().resolve()
        work.mkdir(parents=True, exist_ok=True)
        csv_dir = work / "csv"
        if csv_dir.exists():
            raise ValueError(f"fresh L1 work_dir already staged: {csv_dir}")
        data_receipt = stage_visible_csvs(data_root, csv_dir)
        with (work / _PREP_EVIDENCE_FILE).open("w", encoding="utf-8") as handle:
            json.dump(
                {"schema": _PREP_EVIDENCE_SCHEMA, "data_receipt": data_receipt},
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")

    def train(
        self,
        data_dir: str,
        out_dir: str,
        seed: int,
        work_dir: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        # Clocked from the start of training, not of preparation: the two
        # phases have separate walls and the receipt records this one.
        started = time.monotonic()
        budget = retrain_budget_sec()
        settings = reference_settings(config)
        cdvae_root = verify_cdvae_root()
        gpu_names = require_four_cuda_devices()

        output_root = Path(out_dir).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        if any(output_root.iterdir()):
            raise ValueError(f"fresh L1 model_dir must be empty: {output_root}")

        if not work_dir:
            raise ValueError(
                "L1 requires the prepare phase: train() was called without a "
                "work_dir, so the staged corpus does not exist"
            )
        work = Path(work_dir).expanduser().resolve()
        csv_dir = work / "csv"
        # Under out_dir, not work_dir: the sandbox binds work_dir read-only (it
        # is prepare's output, this phase's input) and gives the phase exactly
        # one writable path -- its own out_dir. The CDVAE runtime writes here,
        # so it has to live on the writable side.
        runtime_dir = output_root / "l1_runtime"
        data_receipt = _load_prep_evidence(work)["data_receipt"]

        # The training wall buys training: corpus staging was paid for out of
        # the separate preparation wall, so the runtime window no longer
        # depends on how long validation happened to take. The packaging
        # reserve stays -- it covers copying the terminal artifacts out after
        # the runtime returns.
        runtime_wall = int(budget - PACKAGING_RESERVE_SEC)
        if runtime_wall < 60:
            raise RuntimeError("the CDVAE training budget is too small to fit")
        log_path = output_root / "training.log"
        _run_runtime(
            cdvae_root=cdvae_root,
            csv_dir=csv_dir,
            runtime_dir=runtime_dir,
            seed=int(seed),
            wall_seconds=runtime_wall,
            settings=settings,
            log_path=log_path,
        )
        runtime_result = _validate_runtime_result(
            runtime_dir,
            expected_gpu_names=gpu_names,
            maximum_runtime_budget_sec=runtime_wall,
        )

        for name in _RUNTIME_ARTIFACTS:
            shutil.copyfile(runtime_dir / name, output_root / name)
        with (output_root / "reference_config.json").open("w", encoding="utf-8") as handle:
            json.dump(settings, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")

        artifact_names = (
            "checkpoint.ckpt",
            "hparams.yaml",
            "lattice_scaler.pt",
            "prop_scaler.pt",
            GEMNET_SCALE_ARTIFACT,
            "runtime_result.json",
            "reference_config.json",
            "training.log",
        )
        artifact_hashes = {
            name: sha256_file(output_root / name) for name in artifact_names
        }
        receipt = {
            "schema": TRAINING_RECEIPT_SCHEMA,
            "method": "CDVAE",
            "cdvae_repository": "https://github.com/txie-93/cdvae",
            "cdvae_commit": CDVAE_COMMIT,
            "source_sanitized": True,
            "source_tree_sha256": CDVAE_TREE_SHA256,
            "random_initialization": True,
            "pretrained_weights_used": False,
            "seed": int(seed),
            "devices": FORMAL_DEVICES,
            "world_size": runtime_result["world_size"],
            "observed_gpu_names": gpu_names,
            "gpu_contract": GPU_CONTRACT,
            "budget_sec": budget,
            "runtime_budget_sec": runtime_result["budget_sec"],
            "runtime_elapsed_sec": runtime_result["elapsed_sec"],
            "fit_budget_sec": runtime_result["fit_budget_sec"],
            "fit_clock_boundary": runtime_result["fit_clock_boundary"],
            "fit_elapsed_sec_at_cutoff": runtime_result[
                "fit_elapsed_sec_at_cutoff"
            ],
            "checkpoint_saved_elapsed_sec": runtime_result[
                "checkpoint_saved_elapsed_sec"
            ],
            "checkpoint_saved_fit_elapsed_sec": runtime_result[
                "checkpoint_saved_fit_elapsed_sec"
            ],
            "structure_only": True,
            "property_labels_available": True,
            "property_labels_used": False,
            "conditioned_properties": [],
            "property": "scaled_lattice",
            "predict_property": False,
            "property_loss_weight": 0.0,
            "statistics_fit_split": "train_only",
            "gradient_split": "train_only",
            "batch_size_per_device": runtime_result["batch_size_per_device"],
            "global_batch_size": runtime_result["global_batch_size"],
            "max_epochs": runtime_result["max_epochs"],
            "teacher_forcing_max_epoch": runtime_result[
                "teacher_forcing_max_epoch"
            ],
            "optimizer": runtime_result["optimizer"],
            "learning_rate": runtime_result["learning_rate"],
            "final_learning_rate": runtime_result["final_learning_rate"],
            "lr_scheduler_enabled": runtime_result["lr_scheduler_enabled"],
            "lr_scheduler": runtime_result["lr_scheduler"],
            "validation_role": "learning_rate_scheduler_only",
            "check_val_every_n_epoch": runtime_result[
                "check_val_every_n_epoch"
            ],
            "validation_count": runtime_result["validation_count"],
            "validation_aggregation_policy": runtime_result[
                "validation_aggregation_policy"
            ],
            "checkpoint_policy": runtime_result["checkpoint_policy"],
            "checkpoint_monitor": runtime_result["checkpoint_monitor"],
            "external_gemnet_scales_used": False,
            "gemnet_scale_policy": GEMNET_SCALE_POLICY,
            "gemnet_scale_count": GEMNET_SCALE_COUNT,
            "gemnet_scale_requires_grad": False,
            "gemnet_scale_artifact": GEMNET_SCALE_ARTIFACT,
            "gemnet_scale_json": {},
            "total_parameter_count": runtime_result["total_parameter_count"],
            "trainable_parameter_count": runtime_result[
                "trainable_parameter_count"
            ],
            "nontrainable_parameter_count": runtime_result[
                "nontrainable_parameter_count"
            ],
            "external_graph_cache_used": runtime_result[
                "external_graph_cache_used"
            ],
            "external_graph_cache_receipt_sha256": runtime_result[
                "external_graph_cache_receipt_sha256"
            ],
            "graph_cache_policy": runtime_result["graph_cache_policy"],
            "terminal_epoch": runtime_result["terminal_epoch"],
            "terminal_global_step": runtime_result["terminal_global_step"],
            "last_validation_loss": runtime_result["last_validation_loss"],
            "direct_sampling": "one_sample_per_latent_no_selection",
            "generation_batch_size": settings["generation"]["batch_size"],
            **data_receipt,
            "artifact_sha256": artifact_hashes,
        }
        # work_dir is this phase's input, and the sandbox binds it read-only:
        # deleting it raises PermissionError and fails the whole run. It is a
        # per-run scratch the verifier discards, so there is nothing to clean.
        _publish_training_manifest(
            output_root=output_root,
            receipt=receipt,
            started=started,
            budget=budget,
        )


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Owner-side CDVAE L1 retraining adapter")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    Trainer().train(args.data_dir, args.out_dir, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
