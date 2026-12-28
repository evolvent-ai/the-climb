"""Frozen task adapter for the pinned, vendored Nanotron DistributedTrainer.

Nanotron owns the training loop, 1F1B forward/backward schedule and DDP gradient
synchronization. The task owns its physical model, initialization, optimizer
bundle, deterministic token stream, BPB evaluation and scorer-compatible files.
No Nanotron model/optimizer defaults are substituted into the benchmark recipe.
"""
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

import torch

NANOTRON_COMMIT = "a1d47c7ef0f2442a25871e9d5aa4105313d1c37a"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/nanotron/src"))

from nanotron.models.base import NanotronModel
from nanotron.parallel.context import ParallelContext
from nanotron.parallel.parameters import NanotronParameter
from nanotron.parallel.pipeline_parallel.engine import OneForwardOneBackwardPipelineEngine
from nanotron.trainer import DistributedTrainer


def register_parameters(model):
    """Attach Nanotron metadata without changing storage, names or aliases."""
    memo = {}
    for module in model.modules():
        for name, parameter in module._parameters.items():
            if parameter is None:
                continue
            if id(parameter) not in memo:
                converted = NanotronParameter(parameter, parameter.requires_grad)
                converted.__dict__.update(parameter.__dict__)
                memo[id(parameter)] = converted
            module._parameters[name] = memo[id(parameter)]


class TaskModel(NanotronModel):
    def __init__(self, core, tokens_per_micro):
        super().__init__()
        self.core = core
        self.tokens_per_micro = tokens_per_micro
        self.input_pp_rank = self.output_pp_rank = 0

    def init_model_randomly(self, config):
        raise RuntimeError("The task initializes its model on CPU before this adapter")

    def forward(self, input_ids, targets):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            summed_nll, _ = self.core(input_ids, targets)
        # The upstream pipeline engine applies the remaining 1 / grad_accum.
        return {"loss": summed_nll / self.tokens_per_micro}


class BundleAdapter:
    def __init__(self, bundle):
        self.bundle = bundle
        self.step_index = 0
        self.stats = {}

    def step(self):
        self.stats = self.bundle.step(self.step_index)
        self.step_index += 1
        if not math.isfinite(float(self.stats["grad_norm"])):
            raise RuntimeError(f"Non-finite gradient at step {self.step_index}")

    def zero_grad(self):
        self.bundle.zero_grad()


class BundleSchedule:
    """Schedules and clipping already belong to the optimizer bundle."""
    def step(self):
        pass


class TaskTrainer(DistributedTrainer):
    def __init__(self, core, bundle, cfg, batches, total_steps, dev_eval,
                 extra_metadata=None):
        # Deliberately adapt construction: upstream __init__ builds a native
        # Nanotron model and optimizer, which would change the frozen recipe.
        # train() and the entire numerical training_step() remain upstream.
        self.task_cfg, self.core, self.batches = cfg, core, batches
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.device = torch.device("cuda", self.local_rank)
        self.parallel_context = ParallelContext(1, 1, self.world)
        wrapped = TaskModel(core, cfg.micro_batch * cfg.model.seq_len)
        self.model = torch.nn.parallel.DistributedDataParallel(
            wrapped, device_ids=[self.local_rank], broadcast_buffers=False,
            process_group=self.parallel_context.dp_pg,
        ) if self.world > 1 else wrapped
        self.optimizer, self.lr_scheduler = BundleAdapter(bundle), BundleSchedule()
        self.grad_accumulator = None  # FP32 parameters, ordinary FP32 gradients.
        self.init_checkpoint_path = None
        self.s3_mover = None
        self.n_micro_batches_per_batch = cfg.grad_accum
        self.global_batch_size = cfg.micro_batch * cfg.grad_accum * self.world
        self.sequence_length = cfg.model.seq_len
        self.tokens_per_step = self.global_batch_size * self.sequence_length
        self.config = NS(
            checkpoints=NS(save_initial_state=False, save_final_state=True,
                           checkpoint_interval=cfg.ckpt_every, load_optimizer=False),
            tokens=NS(train_steps=total_steps), profiler=None,
            parallelism=NS(pp_engine=OneForwardOneBackwardPipelineEngine()),
            optimizer=NS(clip_grad=None), general=NS(ignore_sanity_checks=True),
            logging=NS(iteration_step_info_interval=20),
        )
        self.metadata = NS(last_train_step=0, consumed_train_samples=0,
                           consumed_tokens_total=0, current_stage=NS(
                               consumed_train_samples=0, sequence_length=self.sequence_length))
        self.current_base_dl = None
        self.current_dataloader = self._batches(total_steps)
        self.dev_eval = dev_eval
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log_file = (self.out / "log.jsonl").open("a") if self.rank == 0 else None
        self.run_metadata = dict(
            config=json.loads(cfg.to_json()), world=self.world,
            n_params=sum(p.numel() for p in core.parameters()),
            tokens_per_step=self.tokens_per_step, total_steps=total_steps,
            started_unix=time.time(), training_framework="nanotron",
            nanotron_commit=NANOTRON_COMMIT, **(extra_metadata or {}))
        if self.rank == 0:
            (self.out / "meta.json").write_text(json.dumps(self.run_metadata, indent=2))
            print(json.dumps(self.run_metadata), flush=True)
        self.loss_sum, self.elapsed, self.count = 0., 0., 0

    def _batches(self, total_steps):
        for step in range(total_steps):
            for micro in range(self.task_cfg.grad_accum):
                x, y = self.batches.get(step, micro, self.device)
                yield {"input_ids": x, "targets": y}

    def _update_dataloader_based_on_training_stages(self, dataloaders):
        pass  # The task has exactly one deterministic stream.

    def pre_training(self, **kwargs):
        self.optimizer.zero_grad()  # Also arms Newton's first capture window.

    def training_step(self, dataloader):
        start = time.time()
        result = super().training_step(dataloader)
        self.iteration_timer.end()
        loss = float(result[1])  # Synchronizes GPU work before wall-clock timing.
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {self.iteration_step}")
        self.elapsed += time.time() - start
        self.loss_sum += loss
        self.count += 1
        if self.iteration_step % 20 == 0:
            stats = self.optimizer.stats
            self._log(dict(step=self.iteration_step, loss=round(self.loss_sum / self.count, 4),
                           lr=round(float(stats["lr"]), 6),
                           grad_norm=round(float(stats["grad_norm"]), 3),
                           tok_s=int(self.count * self.tokens_per_step / self.elapsed),
                           step_ms=int(1000 * self.elapsed / self.count)))
            self.loss_sum, self.elapsed, self.count = 0., 0., 0
        if self.iteration_step % self.task_cfg.dev_every == 0 or self.iteration_step == self.last_iter_step:
            bpb, dev_loss = self.dev_eval(self.core, self.task_cfg, self.device, self.world, self.rank)
            self._log(dict(step=self.iteration_step, dev_bpb=round(bpb, 5), dev_loss=round(dev_loss, 5)))
        return result

    def train_step_logs(self, **kwargs):
        pass  # Task log schema is used by the frozen cost scorer.

    def _log(self, record):
        if self.rank == 0:
            print(json.dumps(record), flush=True)
            self.log_file.write(json.dumps(record) + "\n")
            self.log_file.flush()

    def save_checkpoint(self):
        if self.rank == 0:
            state = {key.replace("._orig_mod", "").removeprefix("_orig_mod."): value
                     for key, value in self.core.state_dict().items()}
            checkpoint = dict(model=state, config=json.loads(self.task_cfg.to_json()),
                              step=self.metadata.last_train_step)
            torch.save(checkpoint, self.out / "ckpt.tmp")
            os.replace(self.out / "ckpt.tmp", self.out / "ckpt.pt")
        return self.out

    def post_training(self):
        if self.rank == 0:
            self.run_metadata.update(finished_unix=time.time(),
                                     tokens_served=self.metadata.consumed_tokens_total)
            (self.out / "meta.json").write_text(json.dumps(self.run_metadata, indent=2))
            self.log_file.close()
