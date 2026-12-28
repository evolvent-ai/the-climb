"""Training step for the Eagle3 package: TTT unroll over ttt_length steps with the
fused soft cross-entropy (DeepSpec @005e03b8 compute_eagle3_loss, frozen lib)."""
from deepspec.lib.eagle3_loss import compute_eagle3_loss


def run_batch(model, draft_model, batch, model_args):
    """model = the FSDP/compiled training module; draft_model = the raw module.
    Returns the scalar loss to backpropagate (already normalized per the loss)."""
    return compute_eagle3_loss(
        model=model,
        batch=batch,
        ttt_length=int(draft_model.ttt_length),
        step_loss_decay=float(draft_model.step_loss_decay),
    )
