"""FIXED - the seam between the matrix-element library (Pepper) and Python.

This module is restored from the grader's pristine copy before every scoring
run and is what the grader itself uses to turn your proposals into weights.

The physics
-----------
Pepper evaluates ``gg -> t tbar + 4 gluons`` at sqrt(s) = 13 TeV (NNPDF3.0 NLO
PDFs, its default cuts) on the Chili phase-space parametrisation: a point is a
vector ``y`` of 16 numbers in [0,1]^16 plus a helicity configuration ``h`` in
{0..255} (256 active helicity assignments of the eight external partons). In
the "reference" session used here - no phase-space optimiser, uniform helicity
selection - Pepper returns for each event a weight ``g(y, h)`` such that

    sigma = E_{y ~ U[0,1]^16, h ~ U{0..255}} [ g(y, h) ]      (the cross-section, pb)

A sampler proposes (y, h) from ITS OWN joint density q(y, h), normalised so that
sum_h integral q(y, h) dy = 1, and reports log q for every event. The importance
weight is

    w = g(y, h) / (256 * q(y, h))

whose mean is sigma for ANY valid proposal - that identity is one of the grader's
correctness checks - and whose unweighting efficiency eps_0.001 is the score.

The helicity block
------------------
Pepper draws one helicity configuration per block of 32 consecutive events (a
batching choice inside the library). The proposal contract mirrors it: ``h`` has
one entry per block and all 32 events of a block share it. The per-event
``log_q`` must include the block's log p(h) so that q is the joint density.

Random-number layout (measured, 2026-09-03)
-------------------------------------------
``process_batch`` reads the phase-space random numbers structure-of-arrays:
``r(event, dim) = input[batch_size * dim + event]``, followed by ``batch/32``
helicity-selection numbers. Feeding an array-of-structs layout silently scrambles
events against weights while leaving the integral invariant intact.
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import time

import torch

PROCESS = "g g -> t tb g g g g"
PROC_KEY = "2_6__g__g__t__tb__g__g__g__g"     # Pepper's cache directory name for the process
COLLISION_ENERGY_GEV = 13000
DIM = 16               # Chili random numbers per event
N_HEL = 256            # active helicity configurations
BLOCK = 32             # events per helicity block
BATCH_SIZE = 131072    # Pepper batch (measured throughput knee on H200-class cards)
N_BLOCKS = BATCH_SIZE // BLOCK

# Reference cross-section of the process in THIS configuration (pb), measured with
# Pepper's own adaptive sampler over 1e9 events (see tests/benchmarks/ for the
# grader-side record and its provenance). Any valid proposal's importance weights
# average to this number; the grader's integral check uses its own copy.
SIGMA_REF = 104.786
SIGMA_REF_ERR = 0.019

_RUNCARD = """[main]
process = {process}
collision_energy = {ecm}
n_batches = 1
verbosity = warn
[main.gpu]
batch_size = {batch}
[events]
unweighting_disabled = true
[phase_space]
optimizer = None
cache_path = {cache}
[phase_space.optimization]
n_iter = 0
"""


def write_reference_runcard(path: str, cache_dir: str, batch_size: int = BATCH_SIZE) -> str:
    """Write the reference (optimiser = None, uniform helicity) runcard."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(_RUNCARD.format(process=PROCESS, ecm=COLLISION_ENERGY_GEV, batch=batch_size,
                                cache=os.path.abspath(cache_dir)))
    return path


def pepper_available() -> bool:
    try:
        import pyper  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


class MatrixElement:
    """One Pepper session on one GPU, in the reference configuration.

    Usage::

        me = MatrixElement(device_id=0)          # ~1 min: Pepper builds its process cache
        g  = me.evaluate(y, h)                    # y: (n, 16) float64 cuda in [0,1], h: (n//32,) long
        w  = me.weights(y, h, log_q)              # g / (256 q)

    ``n`` may be any multiple of 32; batches are padded internally. Every call is
    counted (``n_events``, ``eval_time``) so a training script can budget its
    matrix-element cost.

    Initialize Pepper once per worker process. Reuse this session across
    adaptation and training, and close it when the worker's matrix-element work
    is complete; Pepper's MPI lifecycle does not support reinitialization.
    """

    def __init__(self, device_id: int = 0, cache_dir: str | None = None, seed: int = 0,
                 batch_size: int = BATCH_SIZE):
        # Pepper's MPI_Init as a singleton must not spawn an orted (hangs in containers).
        os.environ.setdefault("OMPI_MCA_ess_singleton_isolated", "1")
        os.environ.setdefault("OMPI_MCA_btl_vader_single_copy_mechanism", "none")
        from pyper import Pyper
        self.device = torch.device(f"cuda:{device_id}")
        if cache_dir is None:
            cache_dir = tempfile.mkdtemp(prefix="pepper_cache_")
        cache_dir = os.path.abspath(cache_dir)
        self.cache_dir = cache_dir
        runcard = os.path.join(cache_dir, "reference.ini")
        write_reference_runcard(runcard, cache_dir, batch_size)
        args = ["pepper", f"--pepper-runcard-path={runcard}", f"--pepper-device-id={device_id}",
                f"--pepper-seed={int(seed)}"]
        # Pepper writes `pepper_logs/<process>/` and `pepper_citations.tex` RELATIVE to the
        # current working directory (src/paths.cpp, not configurable). Inside the grader's
        # sandbox the working directory is the read-only submission tree, so every Pepper
        # call runs with the cache directory as cwd - it is the one place this session may
        # write. The caller's cwd is restored after each call.
        with self._in_cache_dir():
            self._pyi = Pyper(args)
        self.bs = int(self._pyi.batch_size())
        self.d = int(self._pyi.n_phase_space())
        self.n_blocks = int(self._pyi.helicity_blocks())
        rns = int(self._pyi.random_numbers_per_batch())
        if self.d != DIM or self.bs % BLOCK != 0 or self.n_blocks != self.bs // BLOCK \
                or rns != self.bs * self.d + self.n_blocks:
            raise RuntimeError(f"unexpected Pepper layout: bs={self.bs} d={self.d} blocks={self.n_blocks} rns={rns}")
        self._in = torch.empty(rns, dtype=torch.float64, device=self.device)
        self._out = torch.zeros(self.bs, dtype=torch.float64, device=self.device)
        self.n_events = 0
        self.eval_time = 0.0
        self._closed = False

    # ------------------------------------------------------------------ core
    @contextlib.contextmanager
    def _in_cache_dir(self):
        prev = os.getcwd()
        os.chdir(self.cache_dir)
        try:
            yield
        finally:
            os.chdir(prev)

    def _evaluate_batch(self, y: torch.Tensor, r_hel: torch.Tensor) -> torch.Tensor:
        self._in[: self.bs * self.d].copy_(y.t().reshape(-1))        # structure-of-arrays
        self._in[self.bs * self.d:].copy_(r_hel)
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with self._in_cache_dir():
            self._pyi.process_batch(self._in.data_ptr(), self._in.numel(),
                                    self._out.data_ptr(), self._out.numel())
        torch.cuda.synchronize(self.device)
        self.eval_time += time.perf_counter() - t0
        return self._out.clone()

    @torch.no_grad()
    def evaluate(self, y: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Reference weights g(y, h). y (n, 16) float64 in [0,1]; h (n//32,) integer in [0, 256)."""
        if self._closed:
            raise RuntimeError("MatrixElement session is closed")
        if y.dim() != 2 or y.shape[1] != self.d:
            raise ValueError(f"y must be (n, {self.d}), got {tuple(y.shape)}")
        n = y.shape[0]
        if n % BLOCK != 0:
            raise ValueError(f"n must be a multiple of {BLOCK}, got {n}")
        if h.shape != (n // BLOCK,):
            raise ValueError(f"h must be ({n // BLOCK},), got {tuple(h.shape)}")
        y = y.to(self.device, torch.float64)
        h = h.to(self.device, torch.long)
        if bool((h < 0).any()) or bool((h >= N_HEL).any()):
            raise ValueError("helicity index out of range")
        # Uniform helicity selection in the reference session: configuration h is
        # the plateau [h/256, (h+1)/256) of the selection random number.
        r_hel = (h.to(torch.float64) + 0.5) / N_HEL
        out = torch.empty(n, dtype=torch.float64, device=self.device)
        for i in range(0, n, self.bs):
            yb, rb = y[i:i + self.bs], r_hel[i // BLOCK:(i + self.bs) // BLOCK]
            m = yb.shape[0]
            if m < self.bs:                                        # pad the tail batch
                pad_y = torch.rand(self.bs - m, self.d, dtype=torch.float64, device=self.device)
                pad_r = torch.rand(self.n_blocks - m // BLOCK, dtype=torch.float64, device=self.device)
                yb, rb = torch.cat([yb, pad_y]), torch.cat([rb, pad_r])
            out[i:i + m] = self._evaluate_batch(yb, rb)[:m]
        self.n_events += n
        return out

    @torch.no_grad()
    def weights(self, y: torch.Tensor, h: torch.Tensor, log_q: torch.Tensor) -> torch.Tensor:
        """Importance weights w = g(y, h) / (256 q(y, h)); their mean estimates sigma."""
        g = self.evaluate(y, h)
        lq = log_q.to(self.device, torch.float64)
        if lq.shape != (y.shape[0],):
            raise ValueError("log_q must have one entry per event")
        return g * torch.exp(-lq - _LOG_N_HEL)

    # ------------------------------------------------------------- lifecycle
    def close(self) -> None:
        if not self._closed:
            with self._in_cache_dir():
                self._pyi.finalize()
            self._closed = True

    def __enter__(self) -> "MatrixElement":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


import math as _math  # noqa: E402
_LOG_N_HEL = _math.log(N_HEL)


def log_q_uniform(n: int, device=None) -> torch.Tensor:
    """log of the reference proposal density (uniform y, uniform h): -log 256 per event."""
    return torch.full((n,), -_LOG_N_HEL, dtype=torch.float64, device=device)
