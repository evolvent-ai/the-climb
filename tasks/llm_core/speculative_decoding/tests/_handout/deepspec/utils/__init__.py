import random

import numpy as np
import torch

from .config import CustomJSONEncoder, config_to_plain_dict, jsonable, to_config_node
from .distributed import (
    StatelessResumableDistributedSampler,
    init_dist,
    is_global_main_process,
    is_local_main_process,
    main_process_first,
    print_on_global_main,
    print_on_local_main,
)
from .io import ensure_dir, safe_symlink
from .metrics import add_metric, flush, reset
from .optim import BF16Optimizer


def seed_all(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


__all__ = [
    "BF16Optimizer",
    "CustomJSONEncoder",
    "StatelessResumableDistributedSampler",
    "add_metric",
    "config_to_plain_dict",
    "ensure_dir",
    "flush",
    "init_dist",
    "is_global_main_process",
    "is_local_main_process",
    "jsonable",
    "main_process_first",
    "print_on_global_main",
    "print_on_local_main",
    "reset",
    "safe_symlink",
    "seed_all",
    "to_config_node",
]
