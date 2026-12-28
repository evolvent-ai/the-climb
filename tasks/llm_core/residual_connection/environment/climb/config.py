"""Run configuration for the residual_connection task trainer.

Architecture and recipe follow SmolLM2-135M's published nanotron pretraining
config (HuggingFaceTB/SmolLM2-nanotron-ckpt, 135M/final/config.yaml): 30
blocks x d576, GQA 9/3, d_ff 1536, seq 2048, rope theta 10000, init
N(0, 1/sqrt(576)), AdamW(0.9, 0.95) eps 1e-8, wd 0.01, clip 1.0, peak lr
3e-3 (SmolLM2's own value), WSD schedule (linear decay to 0 over the final
20% of steps), global batch 1,048,576 tokens. Warmup is the one adapted
knob: SmolLM2 used 2000 steps of a 2M-step run (0.1%); at this task's
~7.6k-step horizon that would be 26% of training, so warmup is 500 steps.

History note (2026-07-21): earlier mHC-reference NaN aborts at 3e-3 and
2.5e-3 were traced to a numerical bug in that reference's Sinkhorn backward
(exp/divide overflow at wide routing-logit spans; fixed with a log-domain
iteration — same math, stable gradients), NOT to the recipe. The lr was
briefly marked provisional and is now locked back at SmolLM2's 3e-3.
"""
from dataclasses import dataclass, field, asdict
import json


@dataclass(frozen=True)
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

    @property
    def n_sublayer(self) -> int:
        return 2 * self.n_layer


@dataclass
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    topology: str = "baseline"          # import spec "module:Class" or builtin name
    seed: int = 1

    # data
    data_dir: str = "/data/fwedu_train"
    dev_bin: str = "/data/eval_fwedu/dev.bin"
    dev_meta: str = "/data/eval_fwedu/dev_meta.json"
    total_tokens: int = 8_000_000_000   # hard budget; training stops exactly here
    micro_batch: int = 64               # sequences per GPU per micro step
    grad_accum: int = 1                 # global batch = micro_batch * grad_accum * world

    # optimizer (shared across all arms; SmolLM2-135M values)
    lr: float = 3e-3
    schedule: str = "wsd"               # "wsd" (stable + linear decay to 0) or "cosine"
    decay_frac: float = 0.2             # WSD: fraction of steps spent decaying
    warmup_steps: int = 500
    min_lr_ratio: float = 0.1           # cosine floor (unused by wsd)
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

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
