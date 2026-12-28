"""THE FROZEN RECIPE. Hash-checked; identical for every reference rung and every
submission. Nothing here is settable from a draft_algo package or a run.

Values are the ones every rung was signed under (maintainer campaign, 2026-08;
see solution/reference.md for how the learning rate was chosen: the papers'
6e-4 was tuned for ~10x this data budget and 1.8e-3 is the measured optimum
of L1 and L2 alike, so it lives in the recipe rather than in any rung).
"""

# --- protocol constants ------------------------------------------------------
GAMMA = 7                       # chain length: <= 7 draft tokens per round, no tree
TARGET_LAYER_IDS = [1, 7, 13, 19, 26]   # target hidden-state taps every drafter may read
MASK_TOKEN_ID = 151669          # Qwen3 vocab slot used as the MASK embedding by block drafters
MAX_LENGTH = 4096               # training sequence cap (tokens)
MIN_LOSS_TOKENS = 14            # samples with fewer supervised tokens are skipped (frozen corpus filter)
CHAT_TEMPLATE = "qwen"

# --- optimization ------------------------------------------------------------
LR = 1.8e-3
WARMUP_RATIO = 0.04
WEIGHT_DECAY = 0.0
PRECISION = "bf16"
LOCAL_BATCH_SIZE = 1
GLOBAL_BATCH_SIZE = 512
NUM_TRAIN_EPOCHS = 5
MAX_GRAD_NORM = 1.0
SHARDING_STRATEGY = "no_shard"
TEACHER_PREFETCH = True         # online teacher forward overlapped on a side stream (bit-identical)
NUM_WORKERS = 4
SAMPLER_SEED = 42               # data order: fixed permutation per epoch, independent of the run seed
DEFAULT_SEED = 1                # rung-signing seed

# --- logging / checkpoints ---------------------------------------------------
LOGGING_STEPS = 10
CHECKPOINTING_STEPS = 1000

# --- evaluation --------------------------------------------------------------
EVAL_TEMPERATURE = 1.0
EVAL_SEED = 980406
EVAL_MAX_NEW_TOKENS = 2048
EVAL_BENCHMARKS = [
    "gsm8k", "math500", "aime25", "humaneval", "mbpp",
    "livecodebench", "mt-bench", "alpaca", "arena-hard-v2",
]

# --- data / target locations (mounted read-only) -----------------------------
TRAIN_JSONL = "/data/train/corpus_130k_filtered.jsonl"
TARGET_MODEL = "/models/qwen3-0.6b"
DEV_PROMPTS_DIR = "/app/eval_prompts/dev"


def train_config():
    """The recipe as the trainer's config node (train/data/logging sections)."""
    return {
        "train": {
            "lr": LR,
            "warmup_ratio": WARMUP_RATIO,
            "weight_decay": WEIGHT_DECAY,
            "precision": PRECISION,
            "local_batch_size": LOCAL_BATCH_SIZE,
            "global_batch_size": GLOBAL_BATCH_SIZE,
            "num_train_epochs": NUM_TRAIN_EPOCHS,
            "max_train_steps": None,
            "max_grad_norm": MAX_GRAD_NORM,
            "sharding_strategy": SHARDING_STRATEGY,
        },
        "data": {
            "train_data_path": TRAIN_JSONL,
            "teacher_prefetch": TEACHER_PREFETCH,
            "min_loss_tokens": MIN_LOSS_TOKENS,
            "chat_template": CHAT_TEMPLATE,
            "max_length": MAX_LENGTH,
            "num_workers": NUM_WORKERS,
        },
        "logging": {
            "logging_steps": LOGGING_STEPS,
            "checkpointing_steps": CHECKPOINTING_STEPS,
        },
    }
