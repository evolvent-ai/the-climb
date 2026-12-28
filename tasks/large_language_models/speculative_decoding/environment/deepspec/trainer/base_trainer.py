"""The frozen trainer (DeepSpec @005e03b8 BaseTrainer, online-teacher form).

What it owns and a submission cannot touch: the optimizer (bf16 master-weight
AdamW + warmup-cosine), the global batch, the step count derived from the
frozen corpus and epoch count, the fixed data order, the frozen target's
feature taps computed online (no feature cache), gradient clipping, logging
(log.jsonl every LOGGING_STEPS) and the harness-written meta.json.

What it delegates to the draft_algo package: building the draft model
(package.modeling.build_draft_model) and the training step
(package.loss.run_batch).

The authoritative rebuild obtains teacher features over a bounded RPC from a
trusted process. Open development runs retain the inline teacher convenience.
"""
from contextlib import nullcontext
import hashlib
import json
import math
import os
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

from deepspec import recipe
from deepspec.data import ConversationCollator, JsonLineDataset
from deepspec.utils import (
    BF16Optimizer,
    StatelessResumableDistributedSampler,
    config_to_plain_dict,
    ensure_dir,
    init_dist,
    is_global_main_process,
    print_on_global_main,
    print_on_local_main,
)
from deepspec.trainer.ckpt_manager import (
    discover_latest_checkpoint,
    load_resume_draft_model,
    load_training_state,
    save_checkpoint,
)
import deepspec.utils.training_logger as training_logger


_PRECISION_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_SHARDING_STRATEGIES = {
    "full_shard": ShardingStrategy.FULL_SHARD,
    "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
    "no_shard": ShardingStrategy.NO_SHARD,
}


def _compute_training_schedule(*, world_size, dataset_size, local_batch_size, global_batch_size,
                               num_train_epochs, max_train_steps=None):
    denom = world_size * local_batch_size
    assert global_batch_size % denom == 0, (
        f"global_batch_size={global_batch_size} must be divisible by world_size*local_batch={denom}"
    )
    gradient_accumulation_steps = global_batch_size // denom
    samples_per_epoch = (dataset_size // global_batch_size) * global_batch_size
    assert samples_per_epoch > 0
    per_rank_samples_per_epoch = samples_per_epoch // world_size
    micro_batches_per_epoch = per_rank_samples_per_epoch // local_batch_size
    steps_per_epoch = micro_batches_per_epoch // gradient_accumulation_steps
    if max_train_steps is None:
        resolved_max_train_steps = int(num_train_epochs) * steps_per_epoch
        resolved_num_train_epochs = int(num_train_epochs)
    else:
        resolved_max_train_steps = int(max_train_steps)
        resolved_num_train_epochs = math.ceil(resolved_max_train_steps / steps_per_epoch)
    return (gradient_accumulation_steps, samples_per_epoch, per_rank_samples_per_epoch,
            micro_batches_per_epoch, steps_per_epoch, resolved_max_train_steps, resolved_num_train_epochs)


def _online_backbone(target_model):
    return getattr(target_model, "model", target_model)


@torch.no_grad()
def forward_target_online(*, target_model, input_ids, attention_mask, target_layer_ids):
    """The frozen target's feature taps, computed inline. Mirrors the upstream
    cache builder tensor-for-tensor (equivalence measured bit-identical on the
    maintainer campaign: max|delta| = 0.000000)."""
    backbone = _online_backbone(target_model)
    layer_modules = backbone.layers
    target_layer_ids = [int(layer_id) for layer_id in target_layer_ids]
    captured, handles = {}, []

    def capture_layer(layer_id: int):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            captured[layer_id] = tensor.detach()
        return hook

    try:
        if -1 in target_layer_ids:
            handles.append(backbone.embed_tokens.register_forward_hook(capture_layer(-1)))
        for layer_id in target_layer_ids:
            if layer_id < 0:
                continue
            handles.append(layer_modules[layer_id].register_forward_hook(capture_layer(layer_id)))
        target_output = target_model(input_ids=input_ids, attention_mask=attention_mask,
                                     output_hidden_states=False, use_cache=False)
        target_last_hidden_states = target_output.last_hidden_state.detach()
        target_hidden_states = (
            torch.cat([captured[layer_id] for layer_id in target_layer_ids], dim=-1) if target_layer_ids
            else target_last_hidden_states.new_empty((*target_last_hidden_states.shape[:-1], 0)))
    finally:
        for handle in handles:
            handle.remove()
        captured.clear()
    return target_hidden_states, target_last_hidden_states


class _TeacherPrefetchIterator:
    """One-batch-lookahead teacher forward on a side CUDA stream (the teacher is
    frozen, so only wall-clock changes; features are record_stream'd)."""

    def __init__(self, source, add_fn):
        self._it = iter(source)
        self._add = add_fn
        self._stream = torch.cuda.Stream()
        self._next = None
        self._done = False
        self._preload()

    def _preload(self):
        try:
            batch = next(self._it)
        except StopIteration:
            self._next, self._done = None, True
            return
        if batch is not None:
            # The batch's host-to-device copies were enqueued on the caller's
            # (current) stream by _CUDAPrefetcher; the teacher runs on the side
            # stream, so make it wait for those copies and pin the inputs to it.
            # Without this the teacher's embedding lookup can race the pinned
            # H2D copy of input_ids (observed: device-side gather assert).
            self._stream.wait_stream(torch.cuda.current_stream())
            for value in batch.values():
                if torch.is_tensor(value):
                    value.record_stream(self._stream)
            with torch.cuda.stream(self._stream):
                batch = self._add(batch)
        self._next = batch

    def __iter__(self):
        return self

    def __next__(self):
        if self._done and self._next is None:
            raise StopIteration
        torch.cuda.current_stream().wait_stream(self._stream)
        batch = self._next
        if batch is not None:
            for value in batch.values():
                if torch.is_tensor(value):
                    value.record_stream(torch.cuda.current_stream())
        self._preload()
        return batch


class _CUDAPrefetcher:
    def __init__(self, dataloader, device):
        self.dataloader, self.device = dataloader, device

    def __iter__(self):
        for batch in self.dataloader:
            if batch is None:
                yield None
                continue
            yield {k: (v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v)
                   for k, v in batch.items()}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class BaseTrainer:
    def __init__(self, local_rank, args, package):
        self.args = args
        self.package = package
        self.device, self.global_rank, self.world_size = init_dist(local_rank)
        self.precision_dtype = _PRECISION_DTYPES[self.args.train.precision]
        self.checkpoint_dir_root = self.args.logging.checkpoint_dir
        self.resume_checkpoint_dir = discover_latest_checkpoint(self.checkpoint_dir_root)
        self.next_micro_step = 0
        self._t_start = time.time()

        if is_global_main_process():
            ensure_dir(self.checkpoint_dir_root)
        training_logger.init(logging_steps=int(self.args.logging.logging_steps),
                             tensorboard_dir=self.args.logging.get("tensorboard_dir"))

        self.draft_model, self.tokenizer = self.build_models()
        if self.resume_checkpoint_dir is not None:
            self.draft_model = load_resume_draft_model(
                resume_checkpoint_dir=self.resume_checkpoint_dir, draft_model=self.draft_model,
                device=self.device, precision_dtype=self.precision_dtype, global_rank=self.global_rank)
        self.n_params_total = sum(p.numel() for p in self.draft_model.parameters())
        self.n_params_trainable = sum(p.numel() for p in self.draft_model.parameters() if p.requires_grad)
        self.model = self.draft_model
        if bool(getattr(self.package.config, "TORCH_COMPILE", True)):
            print_on_local_main("Compiling training model with torch.compile...")
            self.model = torch.compile(self.model, dynamic=True)
        self.model = self._wrap_with_fsdp(self.model)

        # Online teacher: the frozen target runs inline each micro-batch.
        self.train_dataset = JsonLineDataset(data_paths=[str(self.args.data.train_data_path)])
        self.collator = ConversationCollator(
            tokenizer=self.tokenizer, chat_template=str(self.args.data.chat_template),
            max_length=int(self.args.data.max_length), min_loss_tokens=int(self.args.data.min_loss_tokens))
        self.teacher_client = None
        teacher_directory = os.environ.get('TASK_TEACHER_SOCKET_DIR')
        if teacher_directory:
            from deepspec.trainer.teacher_client import TeacherClient
            self.teacher_client = TeacherClient(teacher_directory, local_rank, self.device)
            self.target_model = None
        else:
            # Open development runs may use the inline teacher. The authoritative
            # rebuild has no target model mount and always provides the broker.
            self.target_model = (AutoModel.from_pretrained(self.args.model.target_model_name_or_path,
                                                           dtype=torch.bfloat16, attn_implementation="sdpa")
                                 .to(device=self.device).eval())
            self.target_model.requires_grad_(False)

        (self.gradient_accumulation_steps, self.samples_per_epoch, self.per_rank_samples_per_epoch,
         self.micro_batches_per_epoch, self.steps_per_epoch, self.max_train_steps,
         self.args.train.num_train_epochs) = _compute_training_schedule(
            world_size=self.world_size, dataset_size=len(self.train_dataset),
            local_batch_size=int(self.args.train.local_batch_size),
            global_batch_size=int(self.args.train.global_batch_size),
            num_train_epochs=int(self.args.train.num_train_epochs),
            max_train_steps=self.args.train.max_train_steps)

        self.optimizer = BF16Optimizer(self.draft_model, lr=float(self.args.train.lr),
                                       total_steps=self.max_train_steps,
                                       warmup_ratio=float(self.args.train.warmup_ratio),
                                       weight_decay=float(self.args.train.weight_decay))
        if self.resume_checkpoint_dir is not None:
            resume_state = load_training_state(
                resume_checkpoint_dir=self.resume_checkpoint_dir, optimizer=self.optimizer,
                global_rank=self.global_rank, world_size=self.world_size,
                local_batch_size=int(self.args.train.local_batch_size),
                gradient_accumulation_steps=self.gradient_accumulation_steps,
                micro_batches_per_epoch=self.micro_batches_per_epoch)
            self.next_micro_step = resume_state.next_micro_step
        else:
            print_on_local_main("Training from scratch.")
        self.info_board()

    @property
    def global_step(self):
        return self.next_micro_step // self.gradient_accumulation_steps

    def info_board(self):
        print_on_local_main("***** Running training *****")
        print_on_local_main(f"  Train dataset size = {len(self.train_dataset)}")
        print_on_local_main(f"  Num train epochs = {self.args.train.num_train_epochs}")
        print_on_local_main(f"  Samples per epoch = {self.samples_per_epoch}")
        print_on_local_main(f"  Global batch size = {self.args.train.global_batch_size}")
        print_on_local_main(f"  Gradient accumulation steps = {self.gradient_accumulation_steps}")
        print_on_local_main(f"  Steps per epoch = {self.steps_per_epoch}")
        print_on_local_main(f"  Max train steps = {self.max_train_steps}")
        print_on_local_main(f"  Draft params: total={self.n_params_total:,} trainable={self.n_params_trainable:,}")

    def build_models(self):
        model_args = self.args.model
        public_dir = os.environ.get('TASK_TARGET_PUBLIC')
        target_path = public_dir or model_args.target_model_name_or_path
        tokenizer = AutoTokenizer.from_pretrained(target_path)
        target_config = AutoConfig.from_pretrained(target_path)
        draft_model = self.package.modeling.build_draft_model(target_config=target_config, model_args=model_args)
        draft_model = draft_model.to(device=self.device, dtype=self.precision_dtype)
        # The target checkpoint is used only to copy the FROZEN embedding + lm_head.
        if public_dir:
            from deepspec.trainer.teacher_client import embedding_modules
            target_embed_tokens, target_lm_head = embedding_modules(public_dir, self.precision_dtype)
            target_model = None
        else:
            target_model = AutoModelForCausalLM.from_pretrained(
                model_args.target_model_name_or_path, dtype=self.precision_dtype).to(device="cpu").eval()
            target_embed_tokens = target_model.get_input_embeddings()
            target_lm_head = target_model.get_output_embeddings()
        assert target_lm_head is not None and target_embed_tokens is not None
        draft_model.initialize_embeddings_and_head(embed_tokens=target_embed_tokens, lm_head=target_lm_head, freeze=True)
        del target_model
        return draft_model, tokenizer

    def _wrap_with_fsdp(self, model):
        return FSDP(model, use_orig_params=True,
                    mixed_precision=MixedPrecision(param_dtype=self.precision_dtype, buffer_dtype=self.precision_dtype),
                    sharding_strategy=_SHARDING_STRATEGIES[self.args.train.sharding_strategy])

    def _build_train_dataloader(self, start_offset_samples=0, num_samples=None):
        sampler = StatelessResumableDistributedSampler(
            dataset=self.train_dataset, num_replicas=self.world_size, rank=self.global_rank,
            total_size=self.samples_per_epoch, seed=int(recipe.SAMPLER_SEED),
            start_global_offset_samples=start_offset_samples, num_samples=num_samples)
        return DataLoader(self.train_dataset, batch_size=int(self.args.train.local_batch_size),
                          sampler=sampler, collate_fn=self.collator, num_workers=int(self.args.data.num_workers),
                          pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=4)

    def _checkpoint_kwargs(self):
        return dict(model=self.model, draft_model=self.draft_model, optimizer=self.optimizer,
                    checkpoint_dir_root=self.checkpoint_dir_root, train_config=self.args,
                    next_micro_step=self.next_micro_step,
                    gradient_accumulation_steps=self.gradient_accumulation_steps,
                    global_rank=self.global_rank, world_size=self.world_size,
                    local_batch_size=int(self.args.train.local_batch_size))

    def _maybe_add_target_features(self, batch):
        if batch is None or batch.get("target_hidden_states") is not None:
            return batch
        if self.teacher_client is not None:
            target_hidden, target_last_hidden = self.teacher_client.features(
                batch['input_ids'], batch['attention_mask'], self.draft_model.target_layer_ids)
        else:
            target_hidden, target_last_hidden = forward_target_online(
                target_model=self.target_model, input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"], target_layer_ids=self.draft_model.target_layer_ids)
        batch["target_hidden_states"] = target_hidden
        batch["target_last_hidden_states"] = target_last_hidden
        return batch

    def run_batch(self, batch):
        return self.package.loss.run_batch(self.model, self.draft_model, batch, self.args.model)

    def save_checkpoint(self):
        checkpoint_dir = save_checkpoint(**self._checkpoint_kwargs())
        dist.barrier()
        return checkpoint_dir

    def write_meta(self, *, steps_completed: int):
        """Harness-written record of the run (rank 0). The grader reads THIS."""
        if not is_global_main_process():
            return
        out_dir = os.path.dirname(self.checkpoint_dir_root.rstrip("/"))
        pkg_dir = os.path.dirname(os.path.abspath(self.package.modeling.__file__))
        pkg_files = {}
        for root, _dirs, files in os.walk(pkg_dir):
            for name in sorted(files):
                if name.endswith(".py"):
                    p = os.path.join(root, name)
                    pkg_files[os.path.relpath(p, pkg_dir)] = _sha256_file(p)
        data_path = str(self.args.data.train_data_path)
        manifest = None
        if os.path.isfile(data_path + ".manifest.json"):
            with open(data_path + ".manifest.json", encoding="utf-8") as f:
                manifest = json.load(f)
        meta = {
            "harness": "climb/speculative_decoding",
            "package": self.package.__name__,
            "package_files_sha256": pkg_files,
            "model_args": config_to_plain_dict(self.args.model),
            "recipe": config_to_plain_dict(self.args.train),
            "data": {"train_data_path": data_path, "manifest": manifest,
                     "dataset_size": len(self.train_dataset), "samples_per_epoch": self.samples_per_epoch},
            "seed": int(self.args.seed),
            "world_size": self.world_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "steps_per_epoch": self.steps_per_epoch,
            "max_train_steps": self.max_train_steps,
            "steps_completed": int(steps_completed),
            "n_params_total": int(self.n_params_total),
            "n_params_trainable": int(self.n_params_trainable),
            "train_wall_sec": round(time.time() - self._t_start, 1),
            "torch_version": torch.__version__,
        }
        try:
            import transformers
            meta["transformers_version"] = transformers.__version__
        except Exception:  # noqa: BLE001
            pass
        with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def train(self):
        self.model.train()
        if self.global_step >= self.max_train_steps:
            self.write_meta(steps_completed=self.global_step)
            return
        local_batch_size = int(self.args.train.local_batch_size)
        total_micro_steps = self.max_train_steps * self.gradient_accumulation_steps
        remaining_micro_steps = total_micro_steps - self.next_micro_step
        dataloader = self._build_train_dataloader(
            start_offset_samples=self.next_micro_step * local_batch_size,
            num_samples=remaining_micro_steps * local_batch_size)
        prefetcher = _CUDAPrefetcher(dataloader, self.device)
        if self.teacher_client is None and bool(self.args.data.get("teacher_prefetch", False)):
            prefetcher = _TeacherPrefetchIterator(prefetcher, self._maybe_add_target_features)
            print_on_global_main("[online-teacher] prefetch overlap ENABLED")
        training_logger.start_session(global_step=self.global_step)

        for batch in prefetcher:
            if batch is None:      # collator dropped every sample in it
                continue
            batch = self._maybe_add_target_features(batch)
            should_sync = (self.next_micro_step + 1) % self.gradient_accumulation_steps == 0
            sync_context = nullcontext() if should_sync else self.model.no_sync()
            with sync_context:
                loss = self.run_batch(batch) / self.gradient_accumulation_steps
                loss.backward()
            self.next_micro_step += 1
            if not should_sync:
                continue
            grad_norm = FSDP.clip_grad_norm_(self.model, float(self.args.train.max_grad_norm))
            self.optimizer.step()
            training_logger.on_optimizer_step(
                global_step=self.global_step, next_micro_step=self.next_micro_step,
                micro_batches_per_epoch=self.micro_batches_per_epoch, max_train_steps=self.max_train_steps,
                learning_rate=self.optimizer.get_learning_rate(), grad_norm=grad_norm.item())
            if self.global_step % int(self.args.logging.checkpointing_steps) == 0:
                self.save_checkpoint()

        self.save_checkpoint()
        self.write_meta(steps_completed=self.global_step)

    def clean_up(self):
        if self.teacher_client is not None:
            self.teacher_client.close()
        training_logger.close()
        dist.barrier()
        dist.destroy_process_group()
