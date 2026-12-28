"""One train_reproduce pipeline shared by loop-test and final verification."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import yaml

from . import step_1_submission as submission
from . import step_2_runner as runner
from . import step_3_scorer as scorer

TASK_KIND = "linear_attention"


def evaluate_submission(app_dir: str, tests_dir: str) -> dict:
    """Capture source, restore the handout, train afresh, enforce caps, score."""
    src_dir = rebuild_dir = None
    train_s = 0.

    def reject(reason):
        return {"correctness": 0, "reason": reason, "train_wall_sec": train_s}

    try:
        try:
            if submission.check_frozen(app_dir, tests_dir):
                return reject("backbone_hash")
        except Exception:
            return reject("backbone_hash")
        try:
            src_dir = submission.collect_sources(app_dir, tests_dir)
        except Exception as error:
            print(f"Source capture failed: {error!r}", file=sys.stderr)
            return reject("collect_failed")
        declaration = os.path.join(src_dir, "config.yaml")
        if os.path.isfile(declaration):
            try:
                with open(declaration, encoding="utf-8") as stream:
                    cfg = yaml.safe_load(stream)
                if not isinstance(cfg, dict):
                    return reject("declaration")
                cfg = cfg.get("config", cfg)
                if not isinstance(cfg, dict):
                    return reject("declaration")
            except (OSError, ValueError, yaml.YAMLError):
                return reject("declaration")
        else:
            # Compatibility with existing source submissions. New handouts use
            # config.yaml; a training checkpoint is never required.
            submitted = scorer.find_run_dir(app_dir)
            meta = scorer.read_json(os.path.join(submitted, "meta.json")) if submitted else None
            cfg = (meta or {}).get("config", {})
            cfg = cfg if isinstance(cfg, dict) else {}
        limits = scorer.budgets(tests_dir)
        world = runner.gpu_count()
        if world < 1:
            return reject("no_gpu")
        try:
            micro, accum = runner.resolve_batch(cfg, world)
        except RuntimeError:
            return reject("batch_split")
        try:
            seed = int(cfg.get("seed", 1))
        except (ValueError, TypeError):
            return reject("declaration")
        if seed != 1:
            return reject("seed")
        kwargs = dict(seed=seed, nproc=world, micro_batch=micro, grad_accum=accum,
                      total_tokens=int(limits["train_tokens"]),
                      wall_sec=float(limits["train_wall_sec"]))
        if TASK_KIND == "optimizer_recipe":
            try:
                kwargs["optimizer"], kwargs["opt_json"] = runner.resolve_recipe(cfg)
            except (RuntimeError, ValueError, TypeError):
                return reject("declaration")
        elif TASK_KIND == "residual_connection":
            kwargs["topology"] = str(cfg.get("topology") or "baseline")
            if len(kwargs["topology"]) > 200 or "\x00" in kwargs["topology"]:
                return reject("declaration")
            recipe = scorer.read_json(os.path.join(tests_dir, "_baseline", "recipe.json"))
            try:
                kwargs["lr"] = float(recipe["lr"])
            except (KeyError, ValueError, TypeError):
                return reject("recipe_missing")
        else:
            try:
                kwargs["fla_tilelang"] = runner.resolve_tilelang(cfg)
            except (ValueError, TypeError):
                return reject("declaration")
            if not isinstance(cfg.get("compile_mixers", False), bool):
                return reject("declaration")
            kwargs["compile_mixers"] = cfg.get("compile_mixers", False)
        rebuild_dir = tempfile.mkdtemp(prefix="task_train_reproduce_")
        result = runner.run_training(src_dir, rebuild_dir, **kwargs)
        train_s = round(float(result.get("train_s", 0.)), 1)
        if not result.get("ok"):
            return reject(result.get("reason") or "train_failed")
        reason = scorer.check_caps(rebuild_dir, tests_dir,
                                   expected_backend=kwargs.get("fla_tilelang", "0"))
        if reason:
            return reject(reason)
        # The state contract compares against a secret actual scoring response,
        # so score/audits run first under their original 600-second deadline.
        # A score is released only after the separate 900-second state gate.
        state_probe = {}
        bpb, reason = scorer.score_bpb(rebuild_dir, src_dir, tests_dir,
                                      state_probe=state_probe)
        if bpb is None:
            return reject(reason or "eval_failed")
        reason = scorer.check_contract(rebuild_dir, src_dir, tests_dir, state_probe)
        if reason:
            return reject(reason)
        result = dict(correctness=1, bpb_test=round(bpb, 5), train_wall_sec=train_s)
        warm = scorer._warm_step_ms(os.path.join(rebuild_dir, "log.jsonl"))
        if warm is not None:
            result["warm_step_ms"] = round(warm, 1)
        return result
    finally:
        for directory in (src_dir, rebuild_dir):
            if directory:
                shutil.rmtree(directory, ignore_errors=True)
