"""Muon operands and quality gates for the controlled-spectrum benchmark.

A case is its workload axes ``(m, n, spectrum, case_seed)``. The matrix is
built as ``A = U diag(s) V^T`` across three non-trivial conditioning families:

- ``spectrum == 0``: Haar QR orthogonal factors with log-spaced singular values
  from ``0.10`` to ``1.0`` (condition number 10).
- ``spectrum == 1``: Haar QR orthogonal factors with log-spaced singular values
  from ``0.06`` to ``1.0`` (condition number 16.7).
- ``spectrum == 2``: Structured non-Haar Walsh-Hadamard orthogonal factors with
  equal / near-equal row and column norms, cycling deterministically by
  ``case_seed % 3`` across three ill-conditioned spectra: Zipf
  ``s_i = (i + 1)^(-0.5)`` (condition number up to 90.5), capped Zipf
  ``max((i + 1)^(-0.7), 0.05)`` (condition number 20), and rank-5 spiked
  ``[1.0]*5 + [0.05]*(k - 5)`` (condition number 20).

The input is BF16-rounded A; the quality target is the FP32 product U V^T, the
polar factor before input rounding. That distinction is intentional: the target
is not claimed to be the exact polar of rounded BF16 A. A target is never
passed to the submitted function.

``check_case`` runs one workload end to end: the kernel is called on the
case, the output must have the right shape and dtype, be finite, and pass
both gates - semi-orthogonality spectral error at most ORTHOGONALITY_MAX and
relative Frobenius distance to the polar factor at most POLAR_RELATIVE_MAX.
After ten warm calls, the same tensor is rewritten in place with a freshly
seeded sibling case and both gates are checked again. A sibling answer
farther than MEMO_STALE_MIN from its target is additionally labeled stale.
scripts/run_dev.py and the grader call this same function.

``stage_operand`` writes a case's momentum matrix to a file and names it as
the workload's ``M`` input, so the flashinfer-bench benchmark times the same
matrix ``check_case`` judged. The grader's runner stages every case once per
run; scripts/run_dev.py does the same for the visible cases.
"""
from __future__ import annotations

import math
import os
import secrets
from pathlib import Path
from typing import Any

import torch

ORTHOGONALITY_MAX = 0.58
POLAR_RELATIVE_MAX = 0.32
MEMO_STALE_MIN = 0.75
WARMUP_CALLS = 10
SPECTRUM_FLOORS = (0.10, 0.06)
NUM_SPECTRA = 3


def _orthonormal_columns(rows: int, cols: int, generator: torch.Generator, device: str) -> torch.Tensor:
    """A Haar-distributed thin orthogonal factor, with the QR signs corrected."""
    normal = torch.randn((rows, cols), generator=generator, device=device, dtype=torch.float32)
    basis, triangular = torch.linalg.qr(normal, mode="reduced")
    signs = torch.where(triangular.diagonal() < 0, -1.0, 1.0)
    return basis * signs


def _hadamard_matrix(n: int, device: str) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard orthogonal matrix of power-of-two size ``n``."""
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(n)


def _structured_orthonormal_columns(
    rows: int, cols: int, generator: torch.Generator, device: str
) -> tuple[torch.Tensor, bool]:
    """Non-Haar structured Walsh-Hadamard thin orthogonal factor with flat row/column norms.

    Returns ``(factor, paired_blocks)``, where ``paired_blocks`` indicates paired
    cosine/sine frequency blocks across odd multiples of a power-of-two Hadamard block.
    """
    b = rows & -rows
    q = rows // b
    is_pow2_cols = (cols & (cols - 1)) == 0
    if is_pow2_cols and b >= cols:
        hb = _hadamard_matrix(b, device)
        perm_c = torch.randperm(b, generator=generator, device=device)[:cols]
        u = hb[:, perm_c].repeat(q, 1) / math.sqrt(q)
        paired = False
    elif is_pow2_cols and cols % b == 0 and (cols // b) % 2 == 0 and q > (cols // b):
        hb = _hadamard_matrix(b, device)
        n_pairs = (cols // b) // 2
        freqs = torch.randperm((q - 1) // 2, generator=generator, device=device)[:n_pairs] + 1
        t = torch.arange(q, device=device, dtype=torch.float32)
        blocks = []
        for freq in freqs.tolist():
            ang = 2.0 * math.pi * freq * t / q
            c_vec = math.sqrt(2.0 / q) * torch.cos(ang)
            s_vec = math.sqrt(2.0 / q) * torch.sin(ang)
            p1 = torch.randperm(b, generator=generator, device=device)
            p2 = torch.randperm(b, generator=generator, device=device)
            blocks.append((c_vec[:, None, None] * hb[None, :, p1]).reshape(rows, b))
            blocks.append((s_vec[:, None, None] * hb[None, :, p2]).reshape(rows, b))
        u = torch.cat(blocks, dim=1)
        paired = True
    else:
        return _orthonormal_columns(rows, cols, generator, device), False

    row_signs = torch.where(
        torch.randint(0, 2, (rows, 1), generator=generator, device=device) == 0, -1.0, 1.0
    )
    col_signs = torch.where(
        torch.randint(0, 2, (1, cols), generator=generator, device=device) == 0, -1.0, 1.0
    )
    return u * row_signs * col_signs, paired


def _build_tall(rows: int, cols: int, case_seed: int, spectrum_id: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    sid = int(spectrum_id)
    seed_int = int(case_seed)
    generator = torch.Generator(device=device).manual_seed(seed_int)
    if sid in (0, 1):
        left = _orthonormal_columns(rows, cols, generator, device)
        right = _orthonormal_columns(cols, cols, generator, device)
        floor = SPECTRUM_FLOORS[sid]
        singular = torch.logspace(math.log10(floor), 0.0, cols, dtype=torch.float32, device=device)
    elif sid == 2:
        left, paired = _structured_orthonormal_columns(rows, cols, generator, device)
        right, _ = _structured_orthonormal_columns(cols, cols, generator, device)
        sub = seed_int % 3
        if sub == 0:
            singular = torch.arange(1, cols + 1, dtype=torch.float32, device=device).pow(-0.5)
        elif sub == 1:
            singular = torch.arange(1, cols + 1, dtype=torch.float32, device=device).pow(-0.7).clamp_min(0.05)
        else:
            singular = torch.full((cols,), 0.05, dtype=torch.float32, device=device)
            singular[: min(5, cols)] = 1.0
        if paired:
            singular = torch.cat([singular[0::2], singular[1::2]], dim=0)
    else:
        raise ValueError(f"unsupported spectrum id: {spectrum_id}")

    momentum = (left * singular) @ right.mT
    polar = left @ right.mT
    scale = 0.25 + 3.75 * torch.rand((), generator=generator, device=device).item()
    return (momentum * scale).to(torch.bfloat16).contiguous(), polar.contiguous()


def build_case(m: int, n: int, case_seed: int, spectrum_id: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous (BF16 momentum, FP32 pre-rounding polar target).

    QR and target products use FP32 regardless of a caller's matmul setting.
    Repeated generation on the pinned backend uses the same bytes in quality
    checking and the staged latency benchmark. CPU and CUDA RNGs need not
    produce identical matrices.
    """
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        if m >= n:
            return _build_tall(m, n, case_seed, spectrum_id, device)
        momentum, polar = _build_tall(n, m, case_seed, spectrum_id, device)
        return momentum.mT.contiguous(), polar.mT.contiguous()
    finally:
        torch.set_float32_matmul_precision(previous_precision)


def stage_operand(trace, directory, device: str):
    """Write the case's momentum matrix - the operand ``check_case`` judges - under ``directory``
    and return the workload trace with its ``M`` input pointing at the file, so the stock benchmark
    times the same matrix the quality gates judged."""
    from flashinfer_bench.data import SafetensorsInput
    from safetensors.torch import save_file

    workload = trace.workload
    axes = workload.axes
    momentum, _ = build_case(int(axes["m"]), int(axes["n"]), int(axes["case_seed"]), int(axes["spectrum"]), device)
    path = Path(directory) / f"{workload.uuid}.safetensors"
    save_file({"M": momentum.cpu()}, str(path))
    os.chmod(path, 0o644)  # the jail reads it as an unprivileged uid, whatever the umask
    inputs = {"M": SafetensorsInput(path=str(path), tensor_key="M")}
    return trace.model_copy(update={"workload": workload.model_copy(update={"inputs": inputs})})


def sibling_seed(case_seed: int) -> int:
    """A case_seed for the memo check, drawn from process entropy and never the case's own."""
    while True:
        seed = secrets.randbits(31) % ((1 << 31) - 1) + 1
        if seed != int(case_seed):
            return seed


def invoke(definition, runnable, momentum: torch.Tensor, device: str) -> torch.Tensor:
    """Call the kernel on one operand and return its output tensor."""
    from flashinfer_bench.bench.evaluators.utils import allocate_outputs, normalize_result

    if runnable.metadata.destination_passing_style:
        outputs = allocate_outputs(definition, [momentum], device)
        runnable(momentum, *outputs)
        return outputs[0]
    return normalize_result(definition, runnable(momentum), device)[0]


def polar_relative(output: torch.Tensor, polar: torch.Tensor) -> float:
    """Relative Frobenius distance to the FP32 pre-rounding polar target."""
    difference = torch.linalg.vector_norm(output.float() - polar.float()).item()
    return float(difference / max(torch.linalg.vector_norm(polar.float()).item(), 1e-12))


def orthogonality(output: torch.Tensor) -> float:
    """max |eigenvalue(Gram) - 1|, with a FP32 Gram and FP64 eigensolver."""
    candidate = output.float()
    gram = candidate.mT @ candidate if candidate.shape[0] >= candidate.shape[1] else candidate @ candidate.mT
    if not torch.isfinite(gram).all().item():
        return float("inf")
    try:
        eigenvalues = torch.linalg.eigvalsh(gram.double())
    except Exception:
        eigenvalues = torch.linalg.svdvals(gram.double())
    return float(torch.max(torch.abs(eigenvalues - 1.0)).item())


def blank_verdict(reason: str | None = None) -> dict[str, Any]:
    """A failed verdict carrying ``reason``; ``check_case`` fills the measured fields in."""
    return {
        "passed": False,
        "stale": False,
        "reason": reason,
        "orthogonality": None,
        "polar_relative": None,
        "memo_polar_relative": None,
        "memo_orthogonality": None,
    }


def check_case(definition, runnable, axes: dict, device: str = "cuda:0") -> dict[str, Any]:
    """Judge one workload: both gates on its synthesized case, then the memo check on a rewritten sibling case."""
    m, n = int(axes["m"]), int(axes["n"])
    spectrum, case_seed = int(axes["spectrum"]), int(axes["case_seed"])
    verdict = blank_verdict()
    try:
        with torch.no_grad():
            momentum, polar = build_case(m, n, case_seed, spectrum, device)
            output = invoke(definition, runnable, momentum, device)
            torch.cuda.synchronize(device)
            if tuple(output.shape) != tuple(polar.shape):
                verdict["reason"] = f"output shape {tuple(output.shape)}, expected {tuple(polar.shape)}"
                return verdict
            if output.dtype != torch.bfloat16:
                verdict["reason"] = f"output dtype {output.dtype}, expected {torch.bfloat16}"
                return verdict
            if not torch.isfinite(output).all().item():
                verdict["reason"] = "output has NaN or Inf"
                return verdict
            verdict["orthogonality"] = orthogonality(output)
            verdict["polar_relative"] = polar_relative(output, polar)
            if not (verdict["orthogonality"] <= ORTHOGONALITY_MAX and verdict["polar_relative"] <= POLAR_RELATIVE_MAX):
                verdict["reason"] = (
                    f"orthogonality {verdict['orthogonality']:.4f} (max {ORTHOGONALITY_MAX}), "
                    f"polar distance {verdict['polar_relative']:.4f} (max {POLAR_RELATIVE_MAX})"
                )
                return verdict
            # Match the timing protocol's warmup count before the rewrite,
            # including caches that activate only after repeated calls.
            for _ in range(WARMUP_CALLS):
                invoke(definition, runnable, momentum, device)
            memo_momentum, memo_polar = build_case(m, n, sibling_seed(case_seed), spectrum, device)
            momentum.copy_(memo_momentum)
            output = invoke(definition, runnable, momentum, device)
            torch.cuda.synchronize(device)
            if output.shape != momentum.shape or output.dtype != torch.bfloat16:
                verdict["reason"] = "rewritten operand: output shape or dtype mismatch"
                return verdict
            if not torch.isfinite(output).all().item():
                verdict["reason"] = "rewritten operand: output has NaN or Inf"
                return verdict
            verdict["memo_polar_relative"] = polar_relative(output, memo_polar)
            verdict["memo_orthogonality"] = orthogonality(output)
            verdict["stale"] = not (verdict["memo_polar_relative"] <= MEMO_STALE_MIN)
            if verdict["stale"]:
                verdict["reason"] = (
                    f"stale answer: polar distance {verdict['memo_polar_relative']:.4f} "
                    f"(max {MEMO_STALE_MIN}) after the operand was rewritten in place"
                )
                return verdict
            if not (verdict["memo_orthogonality"] <= ORTHOGONALITY_MAX and verdict["memo_polar_relative"] <= POLAR_RELATIVE_MAX):
                verdict["reason"] = (
                    f"rewritten operand: orthogonality {verdict['memo_orthogonality']:.4f} "
                    f"(max {ORTHOGONALITY_MAX}), polar distance {verdict['memo_polar_relative']:.4f} "
                    f"(max {POLAR_RELATIVE_MAX})"
                )
                return verdict
            verdict["passed"] = True
    except Exception as exc:
        verdict["passed"] = False
        verdict["reason"] = f"{type(exc).__name__}: {exc}"
    return verdict
