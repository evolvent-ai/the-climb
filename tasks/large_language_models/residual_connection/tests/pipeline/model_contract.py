"""Trusted fixed-backbone checks; never import the candidate's model/config."""

MODEL_CONFIG = {
    "n_layer": 30,
    "d_model": 576,
    "n_head": 9,
    "n_kv_head": 3,
    "d_ff": 1536,
    "vocab_size": 49152,
    "seq_len": 2048,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "init_std": 0.041666666666666664,
    "tie_embeddings": True,
}


def validate_model_config(config):
    if type(config) is not dict or config.keys() != MODEL_CONFIG.keys():
        raise ValueError("Incomplete frozen model configuration")
    for key, expected in MODEL_CONFIG.items():
        if type(config[key]) is not type(expected) or config[key] != expected:
            raise ValueError(f"Frozen model configuration mismatch: {key}")


def validate_checkpoint(checkpoint):
    """Check the fresh artifact before passing any model file to a worker.

    Topology parameters remain free under the task's existing parameter cap.
    This checks the fixed backbone schema, not arbitrary candidate execution.
    """
    import torch

    validate_model_config(checkpoint["config"]["model"])
    state = {}
    for name, value in checkpoint["model"].items():
        name = name.replace("._orig_mod", "").removeprefix("_orig_mod.")
        if name in state:
            raise ValueError(f"Duplicate normalized checkpoint key: {name}")
        state[name] = value
    shapes = {"embed.weight": (49152, 576), "lm_head.weight": (49152, 576),
              "final_norm.weight": (576,)}
    for layer in range(30):
        shapes.update({
            f"attn_norms.{layer}.weight": (576,),
            f"mlp_norms.{layer}.weight": (576,),
            f"attns.{layer}.qkv.weight": (960, 576),
            f"attns.{layer}.proj.weight": (576, 576),
            f"mlps.{layer}.gate.weight": (1536, 576),
            f"mlps.{layer}.up.weight": (1536, 576),
            f"mlps.{layer}.down.weight": (576, 1536),
        })
    for name, shape in shapes.items():
        value = state.get(name)
        if type(value) is not torch.Tensor or tuple(value.shape) != shape:
            raise ValueError(f"Frozen checkpoint shape mismatch: {name}")
    if any(name not in shapes and not name.startswith("topology.") for name in state):
        raise ValueError("Unexpected checkpoint backbone key")
    embedding, head = state["embed.weight"], state["lm_head.weight"]
    if embedding.dtype != head.dtype or not torch.equal(embedding, head):
        raise ValueError("Frozen checkpoint embeddings and LM head are not tied")
    return embedding
