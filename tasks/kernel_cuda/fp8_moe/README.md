# fp8_moe

**FP8 MoE**

Optimize the complete DeepSeek FP8 local mixture-of-experts path on NVIDIA B200,
including routing, dispatch, grouped matrix multiplications, SwiGLU, and weighted
reduction.

[Instructions](instruction.md) · [Task configuration](task.toml) ·
[Reference methods](solution/reference.md)

`environment/` supplies the editable kernel, build configuration and fixed public
tools. `tests/` supplies the private verifier and its selected reference packets;
`solution/` keeps the canonical L0–L3 packets and the L3 installer.

Original calibration, audit and development records are preserved at
[commit e582bfedc259a80b1e5535d1bafe123c399a43a3](https://github.com/evolvent-ai/Hundred-Climbs/tree/e582bfedc259a80b1e5535d1bafe123c399a43a3/tasks/kernel_cuda/fp8_moe).
[Reference provenance](solution/reference.md) identifies the archived packages
and their reproduction boundaries.
