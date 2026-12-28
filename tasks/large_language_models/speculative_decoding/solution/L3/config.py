"""4-layer Pure Causal AR with dedicated per-layer target K/V projections (separate_target_kv),
dual early/late target-tap projections, Eagle3-style anchor context fusion at slot k=0,
and balanced Soft-CE + L1 + Direct Expected-Tau distillation.

Static non-exempt params: ~71.3M (<= 170M).
Active reads per round:   ~373.4M (<= 380M).
"""

MODEL_ARGS = dict(
    block_size=7,
    num_ar_layers=4,
    ar_intermediate_size=2048,
    separate_target_kv=True,
    anchor_fuse=True,
    mask_token_id=151669,
    num_anchors=512,
    block_temp_calibration=True,
    loss_decay_gamma=4.0,
    soft_ce_alpha=0.10,
    l1_loss_alpha=0.65,
    tau_loss_alpha=0.25,
)
TORCH_COMPILE = True
