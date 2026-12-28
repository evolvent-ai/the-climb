# speculative_decoding

Design and train a draft model for a frozen Qwen3-0.6B target, including its
architecture, training objective, and proposal strategy. Maximize accepted draft length
while the harness preserves lossless rejection sampling.

Task: `speculative_decoding` · The Climb.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

Inside the image, `/app/draft_algo/` is the editable package and
`/app/deepspec/` is the frozen harness. Upstream notices are in `/app/licenses/`;
public development prompts are in `/app/eval_prompts/dev/`. The corpus at
`/data/train/corpus_130k_filtered.jsonl` and target at `/models/qwen3-0.6b` are
read-only inputs. The fixed `/app/interface.py` provides `train` and `eval`;
the instructions give the commands and contract.
