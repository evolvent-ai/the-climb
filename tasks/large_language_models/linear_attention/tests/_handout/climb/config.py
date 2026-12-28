"""Run configuration (frozen). The recipe follows SmolLM2-135M's published
pretraining config: AdamW(0.9, 0.95) eps 1e-8, wd 0.01, grad clip 1.0, peak
lr 3e-3 with WSD schedule (500-step warmup, stable, linear decay to 0 over
the final 20% of steps), global batch 1,048,576 tokens (512 x 2048), bf16
autocast, 8B tokens served in a fixed order, SmolLM2 tokenizer (49152).

The skeleton is the SmolLM2-135M backbone with the token mixer swapped out:
d_model 576, SwiGLU d_ff 1536, RMSNorm, tied embeddings. The editable
surface (climb/mixer.py) owns the mixer design AND the layer count
(mixer.N_LAYER) — different mixer families have different per-block costs,
and depth is the knob that absorbs them at a fixed parameter budget.

n_layer here is a placeholder default: train.py / eval_bpb.py always
overwrite it from climb.mixer.N_LAYER.
"""
from dataclasses import dataclass, field, asdict
import json


def normalize_fla_tilelang(value) -> str:
    backend = str(value).strip()
    if backend not in ("0", "1"):
        raise ValueError("fla_tilelang must be 0 or 1")
    return backend


@dataclass(frozen=True)
class ModelConfig:
    n_layer: int = 26          # ALWAYS overwritten from climb.mixer.N_LAYER
    d_model: int = 576
    d_ff: int = 1536           # SwiGLU inner width
    vocab_size: int = 49152
    seq_len: int = 2048
    norm_eps: float = 1e-5
    init_std: float = 0.041666666666666664   # 1/sqrt(576), SmolLM2/nanotron init
    tie_embeddings: bool = True

    def __post_init__(self):
        if type(self.n_layer) is not int or not 12 <= self.n_layer <= 36:
            raise ValueError("n_layer must be an integer in [12, 36]")
        frozen = dict(d_model=576, d_ff=1536, vocab_size=49152, seq_len=2048,
                      norm_eps=1e-5, init_std=0.041666666666666664,
                      tie_embeddings=True)
        for name, expected in frozen.items():
            value = getattr(self, name)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"Frozen model configuration changed: {name}")


@dataclass
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: str = "adamw"
    opt_hparams: dict = field(default_factory=dict)
    seed: int = 1

    data_dir: str = "/data/fwedu_train"
    dev_bin: str = "/data/eval_fwedu/dev.bin"
    dev_meta: str = "/data/eval_fwedu/dev_meta.json"
    total_tokens: int = 8_000_000_000
    micro_batch: int = 32
    grad_accum: int = 2

    out_dir: str = "/app/runs/run"
    log_every: int = 20
    dev_every: int = 1000
    ckpt_every: int = 2000
    compile: bool = True
    compile_mixers: bool = False
    fla_tilelang: str = "0"  # Missing in historical checkpoints: backend 0.

    def __post_init__(self):
        self.fla_tilelang = normalize_fla_tilelang(self.fla_tilelang)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @staticmethod
    def from_dict(d: dict) -> "TrainConfig":
        values = dict(d)
        m = ModelConfig(**values.pop("model", {}))
        return TrainConfig(model=m, **values)
