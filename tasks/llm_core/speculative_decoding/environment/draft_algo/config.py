"""Algorithm hyperparameters for the Eagle3 starter (paper-native shape, DeepSpec
config/eagle3: 1 draft layer, TTT length 7, step-loss decay 0.8). Everything the
frozen recipe owns (lr, batch, epochs, data, taps, gamma) is NOT here."""

MODEL_ARGS = dict(
    ttt_length=7,               # <= recipe.GAMMA
    step_loss_decay=0.8,
    draft_num_hidden_layers=1,
)

# Eagle3's TTT unroll has its own flex-attention compile path; the outer
# torch.compile was off for the reference run.
TORCH_COMPILE = False
