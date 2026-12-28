"""Run configuration for the optimizer task trainer.

Architecture follows SmolLM2-135M's published nanotron pretraining config
(HuggingFaceTB/SmolLM2-nanotron-ckpt, 135M/final/config.yaml): 30 blocks x
d576, GQA 9/3, d_ff 1536, seq 2048, rope theta 10000, init N(0, 1/sqrt(576)),
standard pre-norm residual stream. The backbone, data order, token budget and
global batch (1,048,576 tokens) are frozen; the OPTIMIZER — update rule,
parameter grouping, lr/momentum/wd schedules, gradient clipping — is the
editable surface (see optimizer.py). The starter "adamw" bundle reproduces
SmolLM2's own recipe: AdamW(0.9, 0.95) eps 1e-8, wd 0.01, clip 1.0, peak lr
3e-3, WSD (linear decay to 0 over the final 20%), warmup 500 steps (adapted
from SmolLM2's 2000-of-2M as recorded in the residual_connection task).

This file is derived from tasks/llm_core/residual_connection at commit
aac2b3b1; recipe fields moved from TrainConfig into the optimizer bundles.
"""
from dataclasses import dataclass, field, asdict
import json


@dataclass
class ModelConfig:
    n_layer: int = 30          # transformer blocks (2 sublayers each)
    d_model: int = 576
    n_head: int = 9
    n_kv_head: int = 3         # GQA: KV heads (n_head % n_kv_head == 0)
    d_ff: int = 1536           # SwiGLU inner width
    vocab_size: int = 49152    # SmolLM2 tokenizer
    seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    init_std: float = 0.041666666666666664   # 1/sqrt(d_model), nanotron init
    tie_embeddings: bool = True


@dataclass
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: str = "adamw"            # builtin name or import spec "module:Class"
    opt_hparams: dict = field(default_factory=dict)  # overrides for the bundle's defaults
    seed: int = 1

    # data (fixed order; seeds only change initialization)
    data_dir: str = "/data/fwedu_train"
    dev_bin: str = "/data/eval_fwedu/dev.bin"
    dev_meta: str = "/data/eval_fwedu/dev_meta.json"
    total_tokens: int = 8_000_000_000   # hard budget; training stops exactly here
    micro_batch: int = 64               # sequences per GPU per micro step
    grad_accum: int = 1                 # global batch = micro_batch * grad_accum * world

    # logging / checkpointing
    out_dir: str = "/runs/run"
    log_every: int = 20
    dev_every: int = 1000
    ckpt_every: int = 2000
    compile: bool = True

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @staticmethod
    def from_dict(d: dict) -> "TrainConfig":
        m = ModelConfig(**d.pop("model", {}))
        return TrainConfig(model=m, **d)
