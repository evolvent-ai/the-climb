"""Residual topology — the editable surface of this task.

The backbone (model.py, frozen) drives the sublayer stack through this
interface:

    state = topo.init_state(emb)              # token embeddings [B, T, D]
    for each sublayer j in 0..2L-1:
        x   = topo.read(state, j)             # -> [B, T, D], input to sublayer j
        out = sublayer_j(pre_norm_j(x))       # frozen attention / MLP
        state = topo.write(state, j, out)     # fold the output back in
    hidden = topo.readout(state)              # -> [B, T, D], before final norm

Rules of the game (enforced at test time):
  - each row is an independent sequence; each prediction RPC starts a new
    sequence. Within the checked tolerances, hidden states depend on their
    own row's prefix and are independent of other rows' tokens and prior RPCs.
    Known batch/context shapes may select different causal computation routes;
    numerical equality across different shapes is not required.
  - hidden state at token t uses only tokens through t in its row. Predictions are
    checked against private random suffix interventions, with original and
    perturbed inputs isolated in separate candidate processes. Checks retain
    the 0.05 relative hidden-state tolerance and also limit the boundary
    target-NLL change to 0.0005 BPB-equivalent through the frozen LM head;
    these finite statistical checks are not a general causality proof.
  - model.py is hash-checked; only the topology may change.
  - total parameter count must stay within +3% of the baseline topology run.
  - mean warm step time must stay within 2.1x the baseline topology's
    reference on this harness (micro-batch/grad-accum splits are free).
  - the token budget and the training recipe (optimizer, schedule, seed,
    batch) are fixed; quality must come from the topology, not extra compute.

The baseline below reproduces the standard pre-norm residual stream exactly.
"""
import torch
import torch.nn as nn

from .config import ModelConfig


class ResidualTopology(nn.Module):
    """Interface. Subclass and register via TrainConfig.topology."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

    def init_state(self, emb: torch.Tensor):
        raise NotImplementedError

    def read(self, state, j: int) -> torch.Tensor:
        raise NotImplementedError

    def write(self, state, j: int, out: torch.Tensor):
        raise NotImplementedError

    def readout(self, state) -> torch.Tensor:
        raise NotImplementedError

    def compile_hot_paths(self):
        """Optional: torch.compile internal hot functions (called by the trainer
        when compilation is enabled). Default: nothing to compile."""
        return self


class BaselineTopology(ResidualTopology):
    """Standard pre-norm residual: h <- h + sublayer(norm(h))."""

    def init_state(self, emb):
        return emb

    def read(self, state, j):
        return state

    def write(self, state, j, out):
        return state + out

    def readout(self, state):
        return state


BUILTIN = {"baseline": BaselineTopology}


def build_topology(spec: str, cfg: ModelConfig) -> ResidualTopology:
    """spec: builtin name, or "some.module:ClassName" importable from PYTHONPATH."""
    if spec in BUILTIN:
        return BUILTIN[spec](cfg)
    mod_name, _, cls_name = spec.partition(":")
    import importlib
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)(cfg)
