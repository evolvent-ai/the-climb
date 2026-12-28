"""Algorithm hyperparameters for the DFlash rung (paper-native, DeepSpec
config/dflash): 5 draft layers, block 7, no markov head, no confidence head,
CE-only objective. Recipe-owned values (lr, batch, epochs, data, taps) are NOT here."""

MODEL_ARGS = dict(
    block_size=7,               # <= recipe.GAMMA
    num_draft_layers=5,
    mask_token_id=151669,
    num_anchors=512,            # training blocks per sequence (cost-bounded by the step-time cap)
    markov_rank=0,
    markov_head_type="vanilla",
    confidence_head_alpha=0.0,
    confidence_head_with_markov=True,
    loss_decay_gamma=4.0,
    ce_loss_alpha=1.0,
    l1_loss_alpha=0.0,
)
TORCH_COMPILE = True
