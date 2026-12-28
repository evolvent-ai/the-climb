"""Build flashinfer's trtllm fused-MoE module into the grader venv's AOT dir.

Runs once, at image build. The scoring denominator (flashinfer_wrapper_9sdjf3)
and every candidate that wraps flashinfer.fused_moe.trtllm_fp8_block_scale_moe
load the same JIT module, fused_moe_trtllm_sm100. Compiling it cold took
578-1308 s per leg on Modal B200 hosts (2026-09-01 runs): once in the
candidate leg, once in the reference leg, and once more in the stress leg,
where it overran the 600 s per-call cap and zeroed a 45/45-correct candidate.
Each leg runs in a jail with a fresh tmpfs /tmp, so no leg's JIT cache ever
reaches the next one.

flashinfer 0.6.4 consults FLASHINFER_AOT_DIR - <flashinfer>/data/aot when no
flashinfer-jit-cache wheel is installed - before it compiles, and loads a
prebuilt <name>/<name>.so from there with no lock, no ninja and no write. So
the artifact lives inside the read-only /opt/fib-venv every leg already
binds, and the agent's /app/.venv reaches it through the same site-packages.
The build host has no GPU; the caller sets FLASHINFER_CUDA_ARCH_LIST=10.0a,
which names the B200 the way a visible device would (10.0 -> "10.0a").
"""
import os
import shutil

from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module

spec = gen_trtllm_gen_fused_moe_sm100_module()
spec.build(verbose=True)
spec.aot_path.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(spec.jit_library_path, spec.aot_path)
os.chmod(spec.aot_path, 0o644)
print(f"prewarmed {spec.aot_path} ({spec.aot_path.stat().st_size} bytes)")
