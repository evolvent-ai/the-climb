"""speculative_decoding — the frozen training/evaluation harness.

Every file under deepspec/ is listed in task.toml [files].fixed and is
hash-checked at score time. The only surface the grader honours from a
submission is the draft_algo/ package (modeling.py, loss.py, draft_ops.py,
config.py + any helper modules it carries).
"""
