"""Adaptive-grid stage shared by the reference rungs.

Stage 1 of every reference rung runs Pepper's own phase-space optimiser (an
importance-sampling grid per Chili dimension plus helicity-selection weights) via
the `pepper` command-line tool, then loads the resulting grid into torch so the
map psi: [0,1]^16 -> [0,1]^16 and its Jacobian can be evaluated and inverted
exactly. The grid file is text (12 significant digits) and Pepper itself reads
it back from the same file, so the torch map reproduces Pepper's in-memory map
to floating-point precision (verified 1e-16 in the pilot).

Map (Pepper src/vegas_kernel.h):
    xx = x * nd ; ia = floor(xx) clamped to nd-1
    y  = e_{ia-1} + (xx - ia) * (e_ia - e_{ia-1})       with e_{-1} := 0
    J  = prod_j (width_j * nd) = |det dy/dx|
so q_vegas(y | h) = 1 / J(x), and with helicity weights p_v(h) the joint proposal
is q(y, h) = p_v(h) / J(psi^{-1}(y)).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time

import torch

PROCESS = "g g -> t tb g g g g"
PROC_KEY = "2_6__g__g__t__tb__g__g__g__g"
ECM = 13000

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
cache_path = {cache}
[phase_space.optimization]
n_iter = {n_iter}
"""


def pepper_binary() -> str:
    b = os.environ.get("TASK_PEPPER_BIN") or shutil.which("pepper")
    if not b:
        raise FileNotFoundError("the `pepper` executable is not on PATH (matrix element unavailable?)")
    return b


def run_pepper_vegas(out_dir: str, device_id: int = 0, seed: int = 0, n_iter: int = 15,
                     batch_size: int = 131072, log=print) -> tuple[str, str]:
    """Run Pepper's grid + helicity optimisation; return (grid_path, helicity_weights_path).

    Both files land under out_dir/pepper_cache/<process>/ so that the sampler can
    reload them WITHOUT the matrix-element library (the sample phase has none).
    """
    cache = os.path.join(os.path.abspath(out_dir), "pepper_cache")
    os.makedirs(cache, exist_ok=True)
    runcard = os.path.join(out_dir, "vegas.ini")
    with open(runcard, "w") as f:
        f.write(_RUNCARD.format(process=PROCESS, ecm=ECM, batch=batch_size, cache=cache, n_iter=n_iter))
    cmd = [pepper_binary(), runcard, "--device-id", str(device_id), "--seed", str(seed), "--output-disabled"]
    t0 = time.perf_counter()
    log(f"[vegas] {' '.join(cmd)}")
    with open(os.path.join(out_dir, "vegas.log"), "w") as lf:
        subprocess.run(cmd, cwd=out_dir, stdout=lf, stderr=subprocess.STDOUT, check=True)
    grid = os.path.join(cache, PROC_KEY, "t_channel", f"{PROC_KEY}.vegas")
    hel = os.path.join(cache, PROC_KEY, "event_generation")
    for p in (grid, hel):
        if not os.path.isfile(p):
            raise RuntimeError(f"Pepper optimisation did not produce {p}")
    log(f"[vegas] optimisation done in {(time.perf_counter() - t0) / 60:.1f} min")
    return grid, hel


def find_vegas_files(ckpt_dir: str) -> tuple[str, str]:
    cache = os.path.join(ckpt_dir, "pepper_cache", PROC_KEY)
    return os.path.join(cache, "t_channel", f"{PROC_KEY}.vegas"), os.path.join(cache, "event_generation")


class VegasMap:
    """Pepper's piecewise-linear grid map in torch (float64)."""

    def __init__(self, path: str, device):
        with open(path) as f:
            dim, nd = (int(v) for v in f.readline().split())
            rows = []
            for _ in range(dim):
                line = f.readline().strip()
                rows.append([float(v) for v in line[line.find("(") + 1: line.find(")")].split(",")])
        self.dim, self.nd = dim, nd
        e = torch.tensor(rows, dtype=torch.float64, device=device)
        assert e.shape == (dim, nd)
        self.edges = e
        self.left = torch.cat([torch.zeros(dim, 1, dtype=torch.float64, device=device), e[:, :-1]], 1)
        self.width = e - self.left
        self.device = device

    def _gather(self, table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        return table[torch.arange(self.dim, device=idx.device).unsqueeze(0), idx]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B, dim) in [0,1] -> (y, log|det dy/dx|)."""
        xx = x * self.nd
        ia = xx.floor().long().clamp_(0, self.nd - 1)
        left, width = self._gather(self.left, ia), self._gather(self.width, ia)
        y = left + (xx - ia.to(x.dtype)) * width
        return y.clamp(0.0, 1.0), torch.log(width * self.nd).sum(1)

    def inverse(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """y (B, dim) -> (x, log|det dy/dx|) (forward Jacobian at that point)."""
        k = torch.searchsorted(self.edges, y.t().contiguous(), right=True).t().clamp_(0, self.nd - 1)
        left, width = self._gather(self.left, k), self._gather(self.width, k)
        x = (k.to(y.dtype) + (y - left) / width) / self.nd
        return x.clamp_(0.0, 1.0), torch.log(width * self.nd).sum(1)


def helicity_weights(event_generation_path: str, device) -> torch.Tensor:
    """Pepper's optimised helicity-selection probabilities p_v(h), (256,), from the cache file."""
    lines = open(event_generation_path).read().split("\n")
    for i, ln in enumerate(lines):
        if ln.strip().isdigit() and int(ln) > 1 and i + int(ln) < len(lines):
            n = int(ln)
            try:
                p = torch.tensor([float(v) for v in lines[i + 1: i + 1 + n]], dtype=torch.float64, device=device)
            except ValueError:
                continue
            if abs(float(p.sum()) - 1.0) < 1e-9:
                return p / p.sum()
    raise RuntimeError("helicity weights not found in event_generation cache")


class VegasSampler:
    """The adaptive-grid proposal: x ~ U, h ~ p_v (per block), y = psi(x),
    log q(y, h) = log p_v(h) - log J(x)."""

    def __init__(self, ckpt_dir: str, device="cuda:0"):
        grid, hel = find_vegas_files(ckpt_dir)
        self.device = torch.device(device)
        self.vm = VegasMap(grid, self.device)
        self.p_h = helicity_weights(hel, self.device)
        self.cdf = torch.cumsum(self.p_h, 0)

    @torch.no_grad()
    def sample(self, n_blocks: int, seed: int):
        g = torch.Generator(device=self.device)
        g.manual_seed(int(seed))
        n = n_blocks * 32
        x = torch.rand(n, self.vm.dim, dtype=torch.float64, device=self.device, generator=g)
        u = torch.rand(n_blocks, dtype=torch.float64, device=self.device, generator=g)
        hb = torch.searchsorted(self.cdf, u, right=True).clamp_(0, self.p_h.numel() - 1)
        y, logj = self.vm.forward(x)
        log_q = torch.log(self.p_h[hb]).repeat_interleave(32) - logj
        return y.cpu().numpy(), hb.cpu().numpy(), log_q.cpu().numpy()

    @torch.no_grad()
    def log_prob(self, y, h):
        yt = torch.as_tensor(y, dtype=torch.float64, device=self.device).clamp(0.0, 1.0)
        ht = torch.as_tensor(h, dtype=torch.long, device=self.device)
        _, logj = self.vm.inverse(yt)
        return (torch.log(self.p_h[ht]) - logj).cpu().numpy()
