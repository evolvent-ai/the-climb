"""Calibrated DSpark reference: DeepSpec's 5-layer, block-7 architecture,
rank-256 vanilla markov head, confidence objective, and 0.1 CE + 0.9 L1.
The task adds seven jointly learned proposal log-temperatures. Learning rate,
batch size, epochs, data and target taps remain owned by the frozen recipe.
"""

MODEL_ARGS = dict(
    block_size=7,               # <= recipe.GAMMA
    num_draft_layers=5,
    mask_token_id=151669,
    num_anchors=512,            # training blocks per sequence (cost-bounded by the step-time cap)
    markov_rank=256,
    markov_head_type="vanilla",
    confidence_head_alpha=1.0,
    confidence_head_with_markov=True,
    block_temp_calibration=True,
    loss_decay_gamma=4.0,
    ce_loss_alpha=0.1,
    l1_loss_alpha=0.9,
)
TORCH_COMPILE = True
