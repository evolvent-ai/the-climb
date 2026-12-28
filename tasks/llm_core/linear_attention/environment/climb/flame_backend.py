"""Embed the pinned FLAME training loop with the frozen linear-attention experiment.

FLAME owns forward/backward, accumulation, gradient clipping and optimizer-step
ordering. The task supplies its exact model/data/AdamW schedule and records the
existing checkpoint/log protocol. Only data parallelism is enabled.
"""
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

import torch

VENDOR = Path(__file__).resolve().parents[1] / "vendor"
sys.path[:0] = [str(VENDOR / "flame"), str(VENDOR / "torchtitan")]

from flame.components.checkpoint import TrainState
from flame.train import run_training as flame_train
from torchtitan.distributed import ParallelDims
from torchtitan.distributed import utils as dist_utils
from torchtitan.tools.utils import NoColor

FLAME_COMMIT = "24dea9133e2166da89a563afbdcefb7c55615646"
TORCHTITAN_COMMIT = "0b44d4c437c424b6bf719661c0eb4283dc4068bc"


class TaskForward(torch.nn.Module):
    """FLAME keyword/output API; the physical model and loss stay unchanged."""
    def __init__(self, ddp, tokens_per_micro):
        super().__init__()
        self.ddp = ddp
        self.tokens_per_micro = tokens_per_micro

    def forward(self, input_ids, labels, position_ids=None, cu_seqlens=None):
        if cu_seqlens is not None:
            raise ValueError("This task uses fixed, unpacked sequence windows")
        summed_nll, _ = self.ddp(input_ids, labels)
        return NS(loss=summed_nll / self.tokens_per_micro)


class Optimizers:
    """FLAME's optimizer container API backed by the exact task AdamW bundle."""
    def __init__(self, owner):
        self.owner = owner
        self.grad_norm = None
        self.index = 0
        self.stats = {}

    def zero_grad(self):
        self.owner.step_started = time.time()
        self.owner.bundle.zero_grad()

    def step(self):
        if self.grad_norm is None:
            raise RuntimeError("FLAME must clip gradients before the optimizer step")
        self.stats = self.owner.bundle.step(self.index, grad_norm=self.grad_norm)
        self.grad_norm = None
        self.index += 1


class FixedSchedule:
    """The bundle applies the original zero-based WSD LR before AdamW.step."""
    def step(self):
        pass


class TaskMetrics:
    """Keep the established task log schema through the step-end observer."""
    def __init__(self):
        self.ntokens_since_last_log = 0
        self.data_loading_times = []

    def should_log(self, step):
        return False  # The task observer emits the official task cost fields.

    def close(self):
        pass


class TaskCheckpoint:
    def __init__(self, owner):
        self.owner = owner

    def maybe_wait_for_staging(self):
        pass  # Synchronous checkpoint saves preserve the original contract.

    def save(self, step, force=False):
        cfg = self.owner.cfg
        if self.owner.rank == 0 and (force or step % cfg.ckpt_every == 0):
            state = {k.replace("._orig_mod", "").removeprefix("_orig_mod."): v
                     for k, v in self.owner.core.state_dict().items()}
            checkpoint = {"model": state, "config": json.loads(cfg.to_json()), "step": step}
            torch.save(checkpoint, self.owner.out / "ckpt.tmp")
            os.replace(self.owner.out / "ckpt.tmp", self.owner.out / "ckpt.pt")


class KeepGarbageCollection:
    def run(self, step):
        pass  # Preserve the task's Python GC behavior.


class FlameTrainer:
    def __init__(self, core, ddp, bundle, cfg, batches, total_steps, dev_eval,
                 metadata=None, observer=None):
        self.core, self.ddp, self.bundle = core, ddp, bundle
        self.cfg, self.batches, self.total_steps = cfg, batches, total_steps
        self.dev_eval, self.observer = dev_eval, observer
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.device = next(core.parameters()).device
        self.tokens_per_step = cfg.micro_batch * cfg.grad_accum * self.world * cfg.model.seq_len
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_file = (self.out / "log.jsonl").open("a") if self.rank == 0 else None
        self.metadata = dict(metadata or {})
        self.metadata.update(config=json.loads(cfg.to_json()), world=self.world,
            n_params=sum(p.numel() for p in core.parameters()),
            tokens_per_step=self.tokens_per_step, total_steps=total_steps,
            started_unix=time.time(), training_framework="flame",
            flame_commit=FLAME_COMMIT, torchtitan_commit=TORCHTITAN_COMMIT)
        if self.rank == 0:
            (self.out / "meta.json").write_text(json.dumps(self.metadata, indent=2))
            print(json.dumps({"params": self.metadata["n_params"],
                "n_layer": cfg.model.n_layer, "steps": total_steps,
                "tokens_per_step": self.tokens_per_step, "training_framework": "flame"}), flush=True)
        self.optimizers = Optimizers(self)
        self.metrics = TaskMetrics()
        self.last_log = time.time()
        self.loss_sum = self.step_time_sum = self.tok_since = self.step_count = 0

    def _batches(self):
        for step in range(self.total_steps):
            for micro in range(self.cfg.grad_accum):
                x, y = self.batches.get(step, micro, self.device)
                yield {"input_ids": x, "labels": y}

    def _accumulate(self, model, micro):
        if self.world > 1 and micro < self.cfg.grad_accum - 1:
            return self.ddp.no_sync()
        return nullcontext()

    def _clip(self, parameters, max_norm, **kwargs):
        if self.observer is not None:
            self.observer("before_clip", self, self.optimizers.index + 1)
        norm = dist_utils.clip_grad_norm_(parameters, max_norm, **kwargs)
        self.optimizers.grad_norm = norm
        return norm

    def _record(self, row):
        if self.rank == 0:
            print(json.dumps(row), flush=True)
            self.log_file.write(json.dumps(row) + "\n")
            self.log_file.flush()

    def _step_end(self, step, loss, grad_norm):
        loss_value = float(loss.detach())
        stats = self.optimizers.stats
        if not math.isfinite(loss_value) or not math.isfinite(stats["grad_norm"]):
            raise RuntimeError(f"Non-finite training state at step {step}")
        self.loss_sum += loss_value
        self.tok_since += self.tokens_per_step
        self.step_time_sum += time.time() - self.step_started
        self.step_count += 1
        if self.observer is not None:
            self.observer("after_step", self, step)
        if step % 20 == 0:
            self._record({"step": step, "loss": round(self.loss_sum / 20, 4),
                "lr": round(stats["lr"], 6), "grad_norm": round(stats["grad_norm"], 3),
                "tok_s": int(self.tok_since / (time.time() - self.last_log)),
                "step_ms": int(1000 * self.step_time_sum / self.step_count)})
            self.last_log = time.time()
            self.loss_sum = self.step_time_sum = self.tok_since = self.step_count = 0
        # FLAME's stock logger is bypassed; do not retain unbounded per-micro timings.
        self.metrics.data_loading_times.clear()
        self.metrics.ntokens_since_last_log = 0
        if step % self.cfg.dev_every == 0 or step == self.total_steps:
            bpb, dloss = self.dev_eval(self.ddp, self.cfg, self.device, self.world, self.rank)
            self._record({"step": step, "dev_bpb": round(bpb, 5), "dev_loss": round(dloss, 5)})

    def train(self):
        cfg = self.cfg
        dims = ParallelDims(dp_replicate=self.world, dp_shard=1, cp=1, tp=1, pp=1,
                            world_size=self.world, enable_loss_parallel=False)
        mesh = dims.build_mesh(self.device.type) if self.world > 1 else None
        job = NS(training=NS(batch_size=cfg.micro_batch, seq_len=cfg.model.seq_len,
                gradient_accumulation_steps=cfg.grad_accum, steps=self.total_steps,
                max_norm=self.bundle.hp["grad_clip"], skip_nan_inf=False),
            lr_scheduler=NS(warmup_steps=self.bundle.hp["warmup_steps"]),
            profiling=NS(enable_profiling=False, enable_memory_snapshot=False),
            comm=NS(train_timeout_seconds=600))
        wrapped = TaskForward(self.ddp, cfg.micro_batch * cfg.model.seq_len)
        amp = (torch.autocast("cuda", dtype=torch.bfloat16)
               if self.device.type == "cuda" else nullcontext())
        flame_train(job, train_state=TrainState(), model=wrapped,
            model_parts=[self.core], optimizers=self.optimizers,
            lr_schedulers=FixedSchedule(), checkpoint=TaskCheckpoint(self),
            metric_logger=self.metrics, parallel_dims=dims, world_mesh=mesh,
            device=self.device, device_type=self.device.type,
            train_context=dist_utils.get_train_context(False, False),
            maybe_enable_amp=amp, gc_handler=KeepGarbageCollection(),
            dp_degree=self.world, color=NoColor,
            model_param_count=self.metadata["n_params"], data_iterator=iter(self._batches()),
            accumulation_context=self._accumulate, clip_grad_norm=self._clip,
            on_step_end=self._step_end)
        if self.rank == 0:
            self.metadata.update(finished_unix=time.time(),
                                 tokens_served=self.total_steps * self.tokens_per_step)
            (self.out / "meta.json").write_text(json.dumps(self.metadata, indent=2))
            self.log_file.close()
