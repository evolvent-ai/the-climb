"""Training step for the DSpark family: block forward + the published objective
(DeepSpec @005e03b8 compute_dspark_loss, frozen lib): ce_loss_alpha * CE +
l1_loss_alpha * L1(draft, target) + confidence_head_alpha * BCE, with the
exp(-k/loss_decay_gamma) position weighting."""
from deepspec.lib.dspark_loss import compute_dspark_loss


def run_batch(model, draft_model, batch, model_args):
    outputs = model(
        input_ids=batch["input_ids"],
        target_hidden_states=batch["target_hidden_states"],
        loss_mask=batch["loss_mask"],
        target_last_hidden_states=batch["target_last_hidden_states"],
    )
    return compute_dspark_loss(
        outputs=outputs,
        loss_decay_gamma=float(model_args.loss_decay_gamma),
        ce_loss_alpha=float(model_args.ce_loss_alpha),
        l1_loss_alpha=float(model_args.l1_loss_alpha),
        confidence_head_alpha=float(model_args.confidence_head_alpha),
    )
