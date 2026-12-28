# linear_attention

Design a constant-state token mixer for a dense language model under a frozen
pretraining recipe. Segmented execution must reproduce the scored computation within the
recurrent-state limit; model quality is measured by held-out bits per byte.

Task: `linear_attention` · The Climb.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)
