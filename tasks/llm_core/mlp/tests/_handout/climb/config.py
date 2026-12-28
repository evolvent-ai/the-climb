"""Run configuration for the mlp task trainer.

Architecture follows SmolLM2-135M's published nanotron pretraining config
(HuggingFaceTB/SmolLM2-nanotron-ckpt, 135M/final/config.yaml): 30 blocks x
d576, GQA 9/3, seq 2048, rope theta 10000, init N(0, 1/sqrt(576)), standard
pre-norm residual stream. The backbone, data order, token budget, global
batch (1,048,576 tokens) and recipe (SmolLM2's AdamW, horizon-tuned for the
8B budget: lr 7e-3, wd 0.1, WSD decay over the final 60%, warmup 500 — see
optimizer.py) are frozen; the MLP BLOCK — gating structure, activation,
internal width, its own initialization — is the editable surface (see
mlp.py). d_ff = 1536
is the gated reference width; the starter deviates from SmolLM2 in exactly
one place: its MLP is the naive pre-GLU 2-matrix GELU baseline at the
parameter-matched width 2304 (SwiGLU itself is the L1 reference solution).

This file is derived from tasks/llm_core/optimizer at commit 53398af3; the
optimizer selector stays (recipe is fixed for all arms) and ModelConfig
gains the mlp selector.
"""
from dataclasses import dataclass, field, asdict
import json


@dataclass
class ModelConfig:
    n_layer: int = 30          # transformer blocks (2 sublayers each)
    d_model: int = 576
    n_head: int = 9
    n_kv_head: int = 3         # GQA: KV heads (n_head % n_kv_head == 0)
    d_ff: int = 1536           # gated reference width (non-gated parity: 3*d_ff//2)
    vocab_size: int = 49152    # SmolLM2 tokenizer
    seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    init_std: float = 0.041666666666666664   # 1/sqrt(d_model), nanotron init
    tie_embeddings: bool = True
    mlp: str = "gelu"          # builtin name in mlp.py or import spec "module:Class"
    mlp_hparams: dict = field(default_factory=dict)  # overrides for the module's defaults


@dataclass
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: str = "adamw"            # fixed recipe: all arms share the baseline bundle
    opt_hparams: dict = field(default_factory=dict)  # QC-only (sensitivity probes)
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
