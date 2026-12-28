"""FIXED. The frozen electronic-structure protocol. Read it; do not edit it.

Two things live here, and between them they define exactly how a submitted
functional is turned into a number:

  1. THE INJECTION MECHANISM (`attach`) -- how `metagga_functional.py` is wired
     into the GPU SCF, and the shape/finiteness contract its return values must
     satisfy.
  2. THE FROZEN SCF PROTOCOL (`run_single_point`) -- the initial guesses, the
     convergence ladder, the tie tolerance, the diagnostics, and the post-hoc
     dispersion term.

The injection and numerical settings match those used for the reference
calculations. The task records their historical measurement context and timing
eligibility separately from deadline-acceptance maintenance. Editing this file
has no effect on your score: the grader restores it before running anything.

===========================================================================
1. INJECTION
===========================================================================

PySCF's CPU path has `define_xc_`, which accepts a Python callback. The GPU
backend used here does not: its numerical-integration layer calls straight into
CUDA libxc. Running on CPU instead is not viable at this basis-set size. So the
kernel is injected one layer lower, at the point where the integrator asks for
"the functional object for this spin case", and everything downstream -- the
quadrature grids, the potential assembly, the density fitting -- is shared
BIT-FOR-BIT with the built-in functionals.

That sharing is the point. It is verified directly: the starter LSDA routed
through this adapter reproduces the built-in SVWN total energy to <= 1e-8 Ha on
closed-shell, doublet, high-spin and quadruple-zeta cases. Your functional is
therefore measured on the same footing as everything it is compared against.

The measured cost of the Python kernel relative to a compiled libxc one is
1.2-1.4x for the starter. A kernel doing substantially more arithmetic will cost
more; see the wall-clock cap in the task statement.

===========================================================================
2. THE FROZEN SCF PROTOCOL
===========================================================================

Every single point is run the same way, and the settings are not negotiable:

  * UNRESTRICTED throughout, including formally closed-shell singlets. Several
    systems in the evaluation set are genuinely symmetry-broken, and a
    restricted determinant cannot represent them.
  * Basis exactly as the record specifies (def2-QZVPPD, or def2-QZVPP where the
    record says so). Density fitting on. conv_tol 1e-9. Quadrature grid level 3.
  * A SOLUTION SEARCH, not a single convergence. Each point is converged from
    several genuinely different initial guesses and the LOWEST converged energy
    wins. This exists because accepting the first stationary point is wrong: on
    one 3d-metal atom the default guess converges cleanly -- `converged=True` on
    the first attempt, no warning -- onto a configuration 42 kcal/mol above the
    ground state. Multi-valued SCF landscapes are a property of the systems, not
    of any one functional, and a benchmark that does not search them measures
    noise.
  * Per guess, a three-rung convergence ladder: default; then a 0.1 Ha level
    shift; then second-order (Newton) SCF. The second-order rung needs second
    derivatives of the functional, which are obtained by finite-differencing the
    first derivatives your kernel returns -- you are not asked to supply them.
  * The search is skipped for points that are provably single-valued
    (closed-shell, no 3d metal), where all guesses were measured to agree to the
    last bit.

If every guess and every rung fails, the point has NO energy, and every reaction
that touches it is scored at the non-convergence penalty stated in the task
description. Robustness is part of the functional, not a detail.

DFT-D4 dispersion is added AFTER convergence as a fixed post-hoc term, using the
damping parameters `get_d4_parameters()` returns (no dispersion at all if it
returns None). It never enters the self-consistent cycle. A failure to evaluate
it invalidates the point rather than silently dropping the term.
"""

from __future__ import annotations

import numpy as np

# Semilocal variable counts (libxc "polarized"/"unpolarized" MGGA).
_NRHO = {False: 1, True: 2}
_NSIGMA = {False: 1, True: 3}
_NTAU = {False: 1, True: 2}
# Products of separately scaled rho/sigma/tau accumulate more than one rounding
# error. This is still seven orders smaller than the finite-difference step.
_FD_DOMAIN_SLACK = 1e-12


class SemilocalKernelError(RuntimeError):
    """The candidate kernel returned something the SCF cannot consume."""


def _col(a, xp):
    """libxc's 2-D (npoints, nchannel) output layout, contiguous."""
    a = xp.asarray(a, dtype=xp.float64)
    if a.ndim == 1:
        a = a[:, None]
    return xp.ascontiguousarray(a)


def _fd_scales(values, polarized, xp):
    """Density-scaled steps stay meaningful at zero gradient and in vacuum tails."""
    kf2 = ((6 if polarized else 3) * np.pi ** 2) ** (2 / 3)
    n, ns = _NRHO[polarized], _NSIGMA[polarized]
    scales = values.copy()
    for spin in range(n):
        rho = values[:, spin]
        si, ti = n + 2 * spin, n + ns + spin
        scales[:, si] = xp.maximum(values[:, si], 4 * kf2 * rho ** (8 / 3))
        scales[:, ti] = xp.maximum(values[:, ti], 0.3 * kf2 * rho ** (5 / 3))
    if polarized:
        scales[:, 3] = xp.sqrt(scales[:, 2]) * xp.sqrt(scales[:, 4])
    return scales


def _fd_admissible(values, polarized, physical_tau, xp):
    """Positive channels, a PSD gradient Gram matrix, and the kinetic bound.

    The von Weizsaecker bound sigma_ss <= 8*rho_s*tau_s is preserved wherever
    the input satisfies it (as orbital densities do). Inputs outside that bound
    remain available to synthetic kernels; their domain is only rho,tau >= 0/PSD.
    """
    slack = 1 + _FD_DOMAIN_SLACK
    n, ns = _NRHO[polarized], _NSIGMA[polarized]
    positive = [0, 1, 2, 4, 5, 6] if polarized else [0, 1, 2]
    valid = xp.all(values[:, positive] >= 0, axis=1)
    if polarized:
        limit = xp.sqrt(xp.maximum(values[:, 2], 0)) * xp.sqrt(xp.maximum(values[:, 4], 0))
        valid &= xp.abs(values[:, 3]) <= limit * slack
    for spin in range(n):
        kinetic = values[:, n + 2 * spin] <= (
            8 * values[:, spin] * values[:, n + ns + spin] * slack)
        valid &= ~physical_tau[:, spin] | kinetic
    return valid


class CustomXCFun:
    """Duck-type of `gpu4pyscf.dft.libxc.XCfun` backed by a Python kernel.

    `kernel(rho, sigma, tau, spin_polarized, xp)` must return
    `(exc, vrho, vsigma, vtau)` with the shapes listed in the module docstring.
    `exc` is the energy density PER PARTICLE (libxc `zk`), i.e.
    `E_xc = sum_g w_g * rho_total_g * exc_g`.
    """

    def __init__(self, kernel, spin_polarized: bool):
        self.kernel = kernel
        self.spin = "polarized" if spin_polarized else "unpolarized"
        self._spin = 2 if spin_polarized else 1
        self.polarized = spin_polarized
        self.func_id = -1          # not a libxc id; nothing may look it up
        self._family = "MGGA"
        self.calls = 0
        self.grid_points = 0

    def needs_laplacian(self) -> bool:
        return False

    # -- the one method eval_xc_eff calls -------------------------------------
    def compute(self, inp, output=None, do_exc=True, do_vxc=True,
                do_fxc=False, do_kxc=False, do_lxc=False):
        import cupy

        if do_kxc or do_lxc:
            raise SemilocalKernelError(
                "third/fourth XC derivatives are not available for a candidate "
                "functional (only SCF and its second-order rescue are graded)")

        rho = cupy.asarray(inp["rho"], dtype=cupy.float64)
        sigma = cupy.asarray(inp["sigma"], dtype=cupy.float64)
        tau = cupy.asarray(inp["tau"], dtype=cupy.float64)
        ngrids = rho.shape[0]

        exc, vrho, vsigma, vtau = self._call(rho, sigma, tau, cupy)
        self.calls += 1
        self.grid_points += int(ngrids)

        # libxc hands every output back as a 2-D (npoints, nchannel) block --
        # `_check_arrays` allocates `cupy.empty((npoints, size))` even where size
        # is 1 -- and the consumers rely on it: `_nr_uks_task` preallocates
        # `exc = cupy.empty((nset, ngrids, 1))` and assigns `exc[i] = zk`, which
        # fails with "Out shape is mismatched" for a 1-D zk.
        out = {
            "zk": _col(exc, cupy),
            "vrho": _col(vrho, cupy),
            "vsigma": _col(vsigma, cupy),
            # MUST be present: transform_vxc indexes vxc[3] for the tau channel.
            "vlapl": cupy.zeros((ngrids, _NRHO[self.polarized])),
            "vtau": _col(vtau, cupy),
        }
        if do_fxc:
            out.update({k: _col(v, cupy)
                        for k, v in self._fxc(rho, sigma, tau, cupy).items()})
        return out

    # -- kernel invocation + shape/finiteness contract ------------------------
    def _call(self, rho, sigma, tau, xp):
        ngrids = rho.shape[0]
        try:
            res = self.kernel(rho, sigma, tau,
                              spin_polarized=self.polarized, xp=xp)
        except Exception as exc:  # noqa: BLE001 -- surface as a clean protocol error
            raise SemilocalKernelError(
                f"candidate kernel raised {type(exc).__name__}: {exc}") from exc
        if not isinstance(res, (tuple, list)) or len(res) != 4:
            raise SemilocalKernelError(
                "kernel must return exactly (exc, vrho, vsigma, vtau); "
                f"got {type(res).__name__} of length "
                f"{len(res) if hasattr(res, '__len__') else 'n/a'}")
        exc_, vrho, vsigma, vtau = (xp.asarray(x, dtype=xp.float64) for x in res)

        want = {
            "exc": (ngrids,),
            "vrho": (ngrids,) if not self.polarized else (ngrids, 2),
            "vsigma": (ngrids,) if not self.polarized else (ngrids, 3),
            "vtau": (ngrids,) if not self.polarized else (ngrids, 2),
        }
        for name, arr in (("exc", exc_), ("vrho", vrho),
                          ("vsigma", vsigma), ("vtau", vtau)):
            got = tuple(arr.shape)
            # A trailing length-1 axis on the unpolarized channels is harmless.
            if got != want[name] and got != want[name] + (1,):
                raise SemilocalKernelError(
                    f"{name} has shape {got}, expected {want[name]} "
                    f"(spin_polarized={self.polarized}, ngrids={ngrids})")
        return (exc_.reshape(want["exc"]), vrho.reshape(want["vrho"]),
                vsigma.reshape(want["vsigma"]), vtau.reshape(want["vtau"]))

    # -- second derivatives by domain-aware finite differences ---------------
    def _fxc(self, rho, sigma, tau, xp):
        """libxc-labelled second derivatives, differenced from the kernel's vxc.

        Central stencils are used in the interior, second-order one-sided ones
        on a boundary. Natural density scales keep a zero sigma/tau channel from
        incorrectly giving zero curvature, without an absolute floor in vacuum.
        At a zero spin gradient the mixed-sigma stencil moves minimally into the
        PSD cone. At the iso-orbital boundary a sigma/tau directional derivative
        recovers a blocked sigma partial. Empty spin channels use zero curvature
        as a finite regularization; the true density curvature can be singular.

        This approximates a smooth interior limit. It cannot supply an analytic
        Hessian for a nonsmooth candidate or resolve an ill-conditioned alpha in
        extreme density tails. It is used only by the Newton SCF rescue.
        """
        n = _NRHO[self.polarized]
        ns = _NSIGMA[self.polarized]
        values = xp.concatenate([_col(a, xp) for a in (rho, sigma, tau)], axis=1)
        scales = _fd_scales(values, self.polarized, xp)
        physical_tau = xp.stack([
            values[:, n + 2 * s] <= 8 * values[:, s] * values[:, n + ns + s]
            * (1 + _FD_DOMAIN_SLACK) for s in range(n)], axis=1)

        def potentials(v):
            r, s, t = v[:, :n], v[:, n:n + ns], v[:, n + ns:]
            if not self.polarized:
                r, s, t = r[:, 0], s[:, 0], t[:, 0]
            return tuple(_col(a, xp) for a in self._call(r, s, t, xp)[1:])

        base = potentials(values)
        derivs = [None] * values.shape[1]
        # Tau columns are needed to separate the sigma/tau directional stencil.
        order = list(range(n + ns, values.shape[1])) + list(range(n + ns))
        for j in order:
            h = 1e-5 * scales[:, j]
            step = xp.zeros_like(values)
            step[:, j] = h
            valid = lambda v: _fd_admissible(v, self.polarized, physical_tau, xp)
            central = valid(values + step) & valid(values - step)
            forward = ~central & valid(values + step) & valid(values + 2 * step)
            backward = ~central & ~forward & valid(values - step) & valid(values - 2 * step)
            blocked = (h > 0) & ~(central | forward | backward)
            shift = xp.zeros_like(values)
            tangent = xp.zeros_like(h)
            tau_index = None
            if j in [n + 2 * s for s in range(n)]:
                spin = (j - n) // 2
                tau_index = n + ns + spin
                tangent = xp.where(blocked, 1 / (8 * xp.where(values[:, spin] > 0,
                                                             values[:, spin], 1)), 0)
                step[:, tau_index] = h * tangent
                forward |= blocked
            elif self.polarized and j == 3:
                # Least diagonal shift with (saa+d_a)(sbb+d_b) >= (|sab|+h)^2.
                safe = xp.where(scales > 0, scales, 1)
                u, w = values[:, 2] / safe[:, 2], values[:, 4] / safe[:, 4]
                q = xp.abs(values[:, 3]) / safe[:, 3] + 1e-5
                c = xp.maximum(q * q - u * w, 0)
                denom = u + w + xp.sqrt((u + w) ** 2 + 4 * c)
                amount = xp.where(blocked, 2 * c / xp.where(denom > 0, denom, 1), 0)
                for spin in range(n):
                    si, ti = n + 2 * spin, n + ns + spin
                    shift[:, si] = amount * scales[:, si] * (1 + 1e-12)
                    shift[:, ti] = xp.where(physical_tau[:, spin], shift[:, si] /
                        (8 * xp.where(values[:, spin] > 0, values[:, spin], 1)), 0)
                central |= blocked

            offset1 = xp.where(backward, -1, 1)
            offset2 = xp.where(central, -1, xp.where(forward, 2, -2))
            p1 = potentials(values + shift + offset1[:, None] * step)
            p2 = potentials(values + shift + offset2[:, None] * step)
            w0 = xp.where(forward, -1.5, xp.where(backward, 1.5, 0))
            w1 = xp.where(forward, 2, xp.where(backward, -2, 0.5))
            w2 = xp.where(forward, -0.5, xp.where(backward, 0.5, -0.5))
            columns = []
            for block, (b, a, z) in enumerate(zip(base, p1, p2)):
                d = (w0[:, None] * b + w1[:, None] * a + w2[:, None] * z)
                d /= xp.where(h > 0, h, 1)[:, None]
                if tau_index is not None:
                    d -= tangent[:, None] * derivs[tau_index][block]
                columns.append(xp.where((h > 0)[:, None], d, 0))
            derivs[j] = tuple(columns)
        return _pack_fxc(derivs, self.polarized, xp, rho.shape[0])


def _pack_fxc(derivs, polarized, xp, ngrids):
    """Assemble libxc's second-derivative labels from d(vxc)/d(channel).

    libxc packs symmetric mixed derivatives in a fixed order. For polarized MGGA:
        v2rho2      (N,3)  aa, ab, bb
        v2rhosigma  (N,6)  a-aa, a-ab, a-bb, b-aa, b-ab, b-bb
        v2sigma2    (N,6)  aa-aa, aa-ab, aa-bb, ab-ab, ab-bb, bb-bb
        v2rhotau    (N,4)  a-a, a-b, b-a, b-b
        v2sigmatau  (N,6)  aa-a, aa-b, ab-a, ab-b, bb-a, bb-b
        v2tau2      (N,3)  aa, ab, bb
    Unpolarized collapses each to (N,1). The lapl channels are identically zero.
    """
    n = _NRHO[polarized]
    ns = _NSIGMA[polarized]
    nt = _NTAU[polarized]
    r_d, s_d, t_d = 0, n, n + ns   # offsets into `derivs`

    def g(chan, i, which, j):
        """d(v<which>_j) / d(<chan>_i)."""
        base = {"rho": r_d, "sigma": s_d, "tau": t_d}[chan] + i
        block = derivs[base][{"rho": 0, "sigma": 1, "tau": 2}[which]]
        return block if block.ndim == 1 else block[:, j]

    def stack(pairs):
        return xp.stack([0.5 * (a + b) for a, b in pairs], axis=-1)

    if not polarized:
        out = {
            "v2rho2": g("rho", 0, "rho", 0),
            "v2rhosigma": g("sigma", 0, "rho", 0),
            "v2sigma2": g("sigma", 0, "sigma", 0),
            "v2rhotau": g("tau", 0, "rho", 0),
            "v2sigmatau": g("tau", 0, "sigma", 0),
            "v2tau2": g("tau", 0, "tau", 0),
        }
    else:
        # Symmetrise every mixed derivative (the two one-sided estimates differ
        # only by differencing error).
        out = {
            "v2rho2": stack([(g("rho", 0, "rho", 0), g("rho", 0, "rho", 0)),
                             (g("rho", 1, "rho", 0), g("rho", 0, "rho", 1)),
                             (g("rho", 1, "rho", 1), g("rho", 1, "rho", 1))]),
            "v2rhosigma": xp.stack(
                [g("sigma", j, "rho", i) for i in range(2) for j in range(3)], axis=-1),
            "v2sigma2": stack([(g("sigma", 0, "sigma", 0), g("sigma", 0, "sigma", 0)),
                               (g("sigma", 1, "sigma", 0), g("sigma", 0, "sigma", 1)),
                               (g("sigma", 2, "sigma", 0), g("sigma", 0, "sigma", 2)),
                               (g("sigma", 1, "sigma", 1), g("sigma", 1, "sigma", 1)),
                               (g("sigma", 2, "sigma", 1), g("sigma", 1, "sigma", 2)),
                               (g("sigma", 2, "sigma", 2), g("sigma", 2, "sigma", 2))]),
            "v2rhotau": xp.stack(
                [g("tau", j, "rho", i) for i in range(2) for j in range(2)], axis=-1),
            "v2sigmatau": xp.stack(
                [g("tau", j, "sigma", i) for i in range(3) for j in range(2)], axis=-1),
            "v2tau2": stack([(g("tau", 0, "tau", 0), g("tau", 0, "tau", 0)),
                             (g("tau", 1, "tau", 0), g("tau", 0, "tau", 1)),
                             (g("tau", 1, "tau", 1), g("tau", 1, "tau", 1))]),
        }
    # Laplacian channels: this family declares needs_laplacian() False, so every
    # lapl derivative is identically zero -- but the labels must still exist,
    # because eval_xc_eff builds the fxc list positionally. The WIDTHS must match
    # libxc's too: a consumer that slices the fxc block by cumulative offset rather
    # than by name would silently misalign every label after a wrong one.
    widths = ({"v2lapl2": 3, "v2rholapl": 4, "v2lapltau": 4, "v2sigmalapl": 6}
              if polarized else
              {"v2lapl2": 1, "v2rholapl": 1, "v2lapltau": 1, "v2sigmalapl": 1})
    for label, w in widths.items():
        out[label] = xp.zeros((ngrids, w))
    return {k: xp.ascontiguousarray(v) for k, v in out.items()}


class _LibXCShim:
    """Answer every xc-string question for the sentinel, delegate the rest.

    `mf.xc` is set to a sentinel that libxc cannot parse, so anything that calls
    `parse_xc` on it raises KeyError. gpu4pyscf reaches libxc through
    `ni.libxc.<fn>(ks.xc)` in several places that are NOT covered by overriding
    the numint's own methods -- `is_nlc` (rks/uks get_veff and dump_flags),
    `is_hybrid_xc` (get_veff's exact-exchange branch) and `test_deriv_order`
    (the second-order SCF response function). Each is answered here with the
    semilocal, non-hybrid, no-nonlocal-correlation truth; everything else
    (`__version__`, `__reference__`, ...) falls through to the real module.
    """

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def is_nlc(self, xc_code=None):
        return False

    def is_hybrid_xc(self, xc_code=None):
        return False

    def is_meta_gga(self, xc_code=None):
        return True

    def xc_type(self, xc_code=None):
        return "MGGA"

    def hybrid_coeff(self, xc_code=None, spin=0):
        return 0.0

    def nlc_coeff(self, xc_code=None):
        return ()

    def rsh_coeff(self, xc_code=None):
        return (0.0, 0.0, 0.0)

    def needs_laplacian(self, func_id=None):
        return False

    def test_deriv_order(self, xc_code=None, deriv=1, raise_error=False):
        # Second derivatives ARE available (finite-differenced from the
        # candidate's analytic first derivatives), so the Newton/CIAH rescue rung
        # is allowed to proceed. Third order is not, and is never requested.
        return deriv <= 2


def attach(mf, kernel):
    """Route `mf`'s exchange-correlation through `kernel`.

    Returns the same mean-field object. `mf.xc` becomes a sentinel that never
    reaches libxc: every lookup that would parse it is redirected, either on the
    numint instance (`_xc_type`, `hybrid_coeff`, `nlc_coeff`, `rsh_coeff`) or
    through the libxc shim above.
    """
    ni = mf._numint
    holder = {}

    def _init_xcfuns(xc_code, spin=0):
        key = int(bool(spin))
        if key not in holder:
            holder[key] = [(CustomXCFun(kernel, bool(spin)), 1.0)]
        return holder[key]

    # Bound as plain attributes: the class method is lru_cache'd, which would
    # otherwise leak one candidate's kernel into the next SCF in the process.
    ni._init_xcfuns = _init_xcfuns
    ni._xc_type = lambda xc_code: "MGGA"
    ni.hybrid_coeff = lambda xc_code, spin=0: 0.0
    ni.nlc_coeff = lambda xc_code: ()
    ni.rsh_coeff = lambda xc_code: (0.0, 0.0, 0.0)
    # (omega, alpha, hyb) -- the second-order response builder unpacks three.
    ni.rsh_and_hybrid_coeff = lambda xc_code, spin=0: (0.0, 0.0, 0.0)
    ni.libxc = _LibXCShim(ni.libxc)
    mf.xc = "TASK_CANDIDATE_MGGA"
    # `do_nlc` parses mf.xc before consulting is_nlc; pin the answer directly so
    # the sentinel never has to survive PySCF's parser.
    mf.nlc = 0
    mf.do_nlc = lambda: False
    mf._task_xcfuns = holder
    return mf


def kernel_stats(mf) -> dict:
    """Grid-call counters, for the eligibility probe and cost reporting."""
    holder = getattr(mf, "_task_xcfuns", {}) or {}
    calls = sum(f.calls for pairs in holder.values() for f, _ in pairs)
    pts = sum(f.grid_points for pairs in holder.values() for f, _ in pairs)
    return {"kernel_calls": calls, "kernel_grid_points": pts}


# ===========================================================================
# The frozen SCF protocol
# ===========================================================================

import time                                                          # noqa: E402
import traceback                                                     # noqa: E402
from dataclasses import dataclass, field                             # noqa: E402

HARTREE_TO_KCAL = 627.5094740631

# PySCF's SCF default is max_cycle=50; the first rung doubles it.
DEFAULT_MAX_CYCLE = 50
RETRY_LEVEL_SHIFT = 0.1  # Ha

# The convergence ladder, applied per initial guess.
#
# Measured over the transition-metal block x five reference functionals: the
# first two rungs alone leave 17/24 to 23/24 points converged; appending the
# second-order rung takes every functional to 24/24, and TOTAL wall time drops,
# because a failing point otherwise burns two full SCFs for nothing. A stronger
# level shift never rescued anything. "second-order + level shift" is a no-op:
# the CIAH kernel calls get_fock(..., level_shift_factor=0) internally, so the
# shift never enters (verified: the two agree to 3e-14). Neither is in the ladder.
CONVERGENCE_LADDER = (
    {"name": "default", "max_cycle": DEFAULT_MAX_CYCLE * 2},
    {"name": "level_shift", "max_cycle": DEFAULT_MAX_CYCLE, "level_shift": RETRY_LEVEL_SHIFT},
    {"name": "soscf", "max_cycle": DEFAULT_MAX_CYCLE, "soscf": True},
)

# Initial guesses for the solution search. No single alternative suffices: one 3d
# atom is reached only from `vsap`/`1e`, another only from `1e`/`huckel`, two
# diatomics only from `huckel`, and the guess->basin map shifts with basis set.
GUESSES_FULL = ("minao", "1e", "vsap", "huckel", "atom", "bs_triplet")
GUESSES_CLOSED = ("minao", "bs_triplet")

# "bs_triplet" is not a PySCF init_guess name. It is the classic broken-symmetry
# recipe: converge the same geometry as a triplet, then seed the target spin state
# with that spin-polarised density. It exists because the reference calculations
# deliberately break symmetry on three formally closed-shell systems -- which are
# exactly the largest outliers in their subsets when the search is omitted.
BS_GUESS = "bs_triplet"

# Two converged solutions closer than this are the same basin reached twice, not a
# genuine second solution. Used to break ties deterministically (earliest guess in
# the fixed order wins) and to count distinct solutions. 1e-7 Ha == 6e-5 kcal/mol.
SOLUTION_TIE_TOL = 1e-7

# Elements whose open-shell SCF landscape is genuinely multi-valued in this set.
_TRANSITION_METALS = frozenset("Sc Ti V Cr Mn Fe Co Ni Cu Zn".split())


@dataclass(frozen=True)
class Molecule:
    """One single point: geometry in angstrom, charge, 2S+1, and the basis."""

    mol_id: str
    geometry: str
    charge: int
    multiplicity: int   # conventional 2S+1, NOT what PySCF wants
    basis: str

    @property
    def spin(self) -> int:
        """PySCF `mol.spin` == 2S == N_alpha - N_beta."""
        return self.multiplicity - 1

    @property
    def elements(self) -> set:
        return {ln.split()[0] for ln in self.geometry.strip().splitlines() if ln.split()}


@dataclass
class SolutionAttempt:
    guess: str
    strategy: str
    converged: bool
    e_ks: float | None
    wall_sec: float
    error: str = ""


@dataclass
class SinglePoint:
    """Outcome of one single point: the lowest SCF solution found, or nothing."""

    mol_id: str
    e_ks: float | None = None      # lowest converged KS total energy (Ha), D4 excluded
    e_disp: float = 0.0            # post-hoc D4 dispersion energy (Ha)
    converged: bool = False
    attempts: int = 0
    strategy: str = ""             # ladder rung that produced the winning solution
    guess: str = ""                # initial guess that produced the winning solution
    n_solutions: int = 0           # distinct converged energies found
    spread_kcal: float = 0.0       # highest - lowest converged solution
    s_squared: float | None = None
    d_population: float | None = None
    d4_ok: bool = True
    nbas: int = 0
    wall_sec: float = 0.0
    timed_out: bool = False
    error: str = ""
    notes: list = field(default_factory=list)
    trace: list = field(default_factory=list)

    @property
    def energy(self) -> float | None:
        """Evaluation energy = E_KS + E_D4, or None when no solution was found."""
        return None if self.e_ks is None else self.e_ks + self.e_disp


def build_mol(mol: Molecule, *, verbose: int = 0, max_memory: int = 32000):
    from pyscf import gto
    m = gto.Mole()
    m.atom = mol.geometry
    m.unit = "Angstrom"
    m.basis = mol.basis
    m.charge = mol.charge
    m.spin = mol.spin
    m.verbose = verbose
    m.max_memory = max_memory
    m.build()
    return m


def needs_solution_search(mol: Molecule) -> bool:
    """Whether this point can land in more than one SCF basin.

    Measured: main-group closed-shell points are guess-invariant to the last bit,
    while open-shell 3d points differ by tens of kcal/mol between basins. A 3d
    metal in a formal singlet still gets the search, because the reference
    calculations break symmetry on exactly those.
    """
    return mol.spin != 0 or bool(mol.elements & _TRANSITION_METALS)


def _make_mf(m, xc, kernel, nlc=None):
    """Always UKS. `kernel` non-None routes XC through the candidate functional.

    `nlc=False` switches a built-in functional's nonlocal-correlation term off,
    leaving its semilocal body alone. Some built-in names (B97M-V, wB97M-V) carry
    VV10 and the integrator enables it from the NAME, so the body alone is
    otherwise unexpressible -- and the body alone is exactly what a reference rung
    inside the submission's own template has to be. The candidate branch needs no
    such knob: `attach` pins the term off unconditionally, because a kernel handed
    nothing but rho/sigma/tau cannot carry a nonlocal term in the first place.
    """
    from gpu4pyscf import dft as gdft
    mf = gdft.UKS(m, xc=xc if kernel is None else "SVWN")
    if kernel is not None:
        attach(mf, kernel)
    elif nlc is False:
        mf.nlc = 0
        mf.do_nlc = lambda: False   # do_nlc parses mf.xc before consulting is_nlc
    return mf


def d4_energy(m, xc_for_damping, params=None) -> float:
    """DFT-D4 dispersion energy (Ha).

    `xc_for_damping` selects a published damping-parameter set. `params`, when
    given, overrides it with an explicit {s6,s8,s9,a1,a2,alp} set -- the hook
    `get_d4_parameters()` feeds. The override goes through `set_param` AFTER
    construction; the constructor has no `params` keyword.
    """
    from pyscf.dispersion import dftd4
    # The base name is inert when `params` is given: every one of the six damping
    # parameters is supplied below (with an explicit default for any the candidate
    # omits), so nothing from the named set survives. It is only a constructor
    # requirement. `atm=True` keeps the three-body term on, as in the reference runs.
    model = dftd4.DFTD4Dispersion(m, xc=xc_for_damping or "PBE", atm=True)
    if params is not None:
        model.set_param(
            s8=float(params.get("s8", 1.0)), a1=float(params.get("a1", 0.4)),
            a2=float(params.get("a2", 5.0)), s6=float(params.get("s6", 1.0)),
            s9=float(params.get("s9", 1.0)), alp=float(params.get("alp", 16.0)),
        )
    return float(model.get_dispersion()["energy"])


def _to_numpy(x):
    return x.get() if hasattr(x, "get") else np.asarray(x)


def _diagnostics(mf, m):
    """(<S^2>, d-population on the heaviest atom).

    Either quantity catches the failure mode `converged` does not: a wrong
    d-occupation shows up directly in the d-population, spin contamination in
    <S^2>. Reported, never scored.
    """
    s2 = None
    try:
        s2 = float(_to_numpy(mf.spin_square()[0]))
    except Exception:  # noqa: BLE001 -- a missing diagnostic must not fail the point
        pass
    dpop = None
    try:
        heaviest = int(np.argmax(m.atom_charges()))
        labels = m.ao_labels()
        idx = [i for i, lab in enumerate(labels)
               if int(lab.split()[0]) == heaviest and "d" in lab.split()[2]]
        if idx:
            dm = _to_numpy(mf.make_rdm1())
            if dm.ndim == 3:
                dm = dm[0] + dm[1]
            s = _to_numpy(m.intor_symmetric("int1e_ovlp"))
            dpop = float(np.einsum("ij,ji->i", dm, s)[idx].sum())
    except Exception:  # noqa: BLE001
        pass
    return s2, dpop


def cpu_init_guess_dm(m, guess):
    """Build an initial density matrix on the CPU, for handing to the GPU SCF.

    The GPU backend implements only three of PySCF's initial guesses (`minao`,
    `huckel`, `atom`); `1e` dies on an implicit device->host conversion and `vsap`
    is simply absent. Those two are not optional: on one 3d atom they are the ONLY
    guesses that reach the ground state. Building the guess density on the CPU and
    passing it as `dm0` makes the guess set backend-independent, which is what a
    frozen protocol wants anyway. Cost is one small matrix build per guess.
    """
    from pyscf import dft as cpu_dft, scf as cpu_scf
    proto = cpu_dft.UKS(m)   # UKS so vsap (a DFT-only guess) exists
    dm = np.asarray({
        "minao": proto.init_guess_by_minao,
        "atom": proto.init_guess_by_atom,
        "huckel": proto.init_guess_by_huckel,
        "1e": proto.init_guess_by_1e,
        "vsap": proto.init_guess_by_vsap,
    }[guess](m))
    if dm.ndim == 2:                       # restricted-shaped -> split over spins
        dm = np.repeat(dm[None] * 0.5, 2, axis=0)
    if guess == "minao" and m.spin != 0:
        # PySCF's own minao path for UHF perturbs the two spins; reproduce it so
        # this route matches `mf.init_guess = "minao"` rather than a symmetrised
        # variant of it.
        dm = np.asarray(cpu_scf.uhf.UHF(m).init_guess_by_minao(m))
    return dm


def _configure(mf, *, conv_tol, grids_level, density_fit):
    if density_fit:
        mf = mf.density_fit()
    mf.grids.level = grids_level
    mf.conv_tol = conv_tol
    return mf


def _past_deadline(deadline):
    return deadline is not None and time.monotonic() > deadline


def _bs_triplet_dm(m, xc, kernel, *, conv_tol, grids_level, density_fit, nlc=None,
                   deadline=None):
    """Spin-polarised seed: converge the triplet, hand back its density matrix.

    Returns None if the triplet itself will not converge; the caller then just
    skips this guess.
    """
    m_trip = m.copy()
    m_trip.spin = m.spin + 2
    m_trip.build(dump_input=False, parse_arg=False)
    mf = _configure(_make_mf(m_trip, xc, kernel, nlc), conv_tol=max(conv_tol, 1e-7),
                    grids_level=grids_level, density_fit=density_fit)
    mf.max_cycle = DEFAULT_MAX_CYCLE
    if _past_deadline(deadline):
        return None
    mf.kernel()
    return mf.make_rdm1() if mf.converged else None


def _converge_one(m, xc, kernel, guess, *, conv_tol, grids_level, density_fit,
                  ladder, deadline, nlc=None):
    """Converge from one initial guess, escalating through the ladder."""
    attempts = []
    dm0 = None
    try:
        if guess == BS_GUESS:
            dm0 = _bs_triplet_dm(m, xc, kernel, conv_tol=conv_tol,
                                 grids_level=grids_level, density_fit=density_fit,
                                 nlc=nlc, deadline=deadline)
        else:
            dm0 = cpu_init_guess_dm(m, guess)
    except Exception as exc:  # noqa: BLE001
        attempts.append(SolutionAttempt(guess, "seed", False, None, 0.0,
                                        f"{type(exc).__name__}: {exc}"[:200]))
    if dm0 is None or _past_deadline(deadline):
        return None, "", None, attempts
    if not hasattr(dm0, "get"):
        # The DIIS path silently accepts a host dm0, but the second-order path
        # raises "Unsupported type <class 'numpy.ndarray'>" -- so a point that
        # needs the rescue rung would fail for EVERY guess unless the seed is
        # already on the device.
        import cupy
        dm0 = cupy.asarray(dm0)

    for rung in ladder:
        if _past_deadline(deadline):
            attempts.append(SolutionAttempt(guess, rung["name"], False, None, 0.0,
                                            "wall-clock cap reached"))
            break
        t0 = time.perf_counter()
        try:
            mf = _configure(_make_mf(m, xc, kernel, nlc), conv_tol=conv_tol,
                            grids_level=grids_level, density_fit=density_fit)
            mf.max_cycle = rung.get("max_cycle", DEFAULT_MAX_CYCLE)
            if "level_shift" in rung:
                mf.level_shift = rung["level_shift"]
            if rung.get("soscf"):
                mf = mf.newton()
                mf.max_cycle = rung.get("max_cycle", DEFAULT_MAX_CYCLE)
            if _past_deadline(deadline):
                attempts.append(SolutionAttempt(guess, rung["name"], False, None,
                                                time.perf_counter() - t0,
                                                "wall-clock cap reached"))
                break
            e = mf.kernel(dm0=dm0)
            dt = time.perf_counter() - t0
            if mf.converged and np.isfinite(float(e)):
                attempts.append(SolutionAttempt(guess, rung["name"], True, float(e), dt))
                return float(e), rung["name"], mf, attempts
            attempts.append(SolutionAttempt(guess, rung["name"], False, None, dt))
        except Exception as exc:  # noqa: BLE001 -- one rung failing must not kill the rest
            attempts.append(SolutionAttempt(
                guess, rung["name"], False, None, time.perf_counter() - t0,
                f"{type(exc).__name__}: {exc}"[:200]))
    return None, "", None, attempts


def run_single_point(mol, xc="SVWN", *, kernel=None, disp=None, d4_params=None,
                     conv_tol=1e-9, grids_level=3, density_fit=True,
                     guesses=None, ladder=CONVERGENCE_LADDER,
                     max_wall_sec=None, verbose=0, nlc=None) -> SinglePoint:
    """Run one single point and return the LOWEST SCF solution found.

    `kernel` non-None injects a candidate functional and `xc` is ignored;
    otherwise `xc` names a built-in functional. `disp` selects the post-hoc D4
    damping set (None = no dispersion term). `nlc=False` drops a built-in
    functional's nonlocal-correlation term, which is how a reference rung is
    restricted to the same semilocal template a submission is (see `_make_mf`);
    it has no effect on the candidate branch, where the term is already off.
    `max_wall_sec` caps the complete calculation, from molecule construction
    through all guesses, diagnostics and D4. Exceeding it invalidates the whole
    point, including any earlier converged solution. Worker response/kill grace
    does not extend this calculation deadline.
    """
    out = SinglePoint(mol_id=mol.mol_id)
    t0 = time.perf_counter()
    deadline = None if not max_wall_sec else time.monotonic() + float(max_wall_sec)
    try:
        m = build_mol(mol, verbose=verbose)
        out.nbas = m.nao_nr()
        if guesses is None:
            guesses = GUESSES_FULL if needs_solution_search(mol) else GUESSES_CLOSED

        best_e = best_mf = None
        best_strategy = best_guess = ""
        converged_energies = []
        for guess in guesses:
            if _past_deadline(deadline):
                out.timed_out = True
                break
            e, strategy, mf, attempts = _converge_one(
                m, xc, kernel, guess, conv_tol=conv_tol, grids_level=grids_level,
                density_fit=density_fit, ladder=ladder, deadline=deadline, nlc=nlc)
            out.trace.extend(attempts)
            out.attempts += len(attempts)
            if _past_deadline(deadline):
                out.timed_out = True
                break
            if e is None:
                continue
            converged_energies.append(e)
            if best_e is None or e < best_e - SOLUTION_TIE_TOL:
                best_e, best_mf = e, mf
                best_strategy, best_guess = strategy, guess

        if best_e is not None and not out.timed_out:
            out.e_ks = best_e
            out.converged = True
            out.strategy, out.guess = best_strategy, best_guess
            distinct = sorted(converged_energies)
            out.n_solutions = 1 + sum(1 for a, b in zip(distinct, distinct[1:])
                                      if abs(b - a) > SOLUTION_TIE_TOL)
            out.spread_kcal = (max(converged_energies) - min(converged_energies)) * HARTREE_TO_KCAL
            out.s_squared, out.d_population = _diagnostics(best_mf, m)
        else:
            # Surface the per-attempt errors rather than a bare "not converged":
            # they are the only diagnosis available.
            errs = [a.error for a in out.trace if a.error]
            out.error = errs[-1] if errs else (
                "wall-clock cap reached before any solution" if out.timed_out
                else "no guess converged (max_cycle exhausted)")
    except Exception as exc:  # noqa: BLE001
        out.error = f"{type(exc).__name__}: {exc}"[:200]
        tb = traceback.format_exc(limit=3).strip().splitlines()
        out.notes.append(tb[-1] if tb else "")
    finally:
        if _past_deadline(deadline):
            out.timed_out = True
        # D4 gets its OWN guard. Folded into the SCF try-block it would leave
        # converged=True with e_disp=0.0 -- the whole dispersion term silently
        # dropped, indistinguishable from the single-atom records whose D4 really
        # is zero.
        if out.converged and not out.timed_out and disp is not None:
            try:
                d4_mol = build_mol(mol, verbose=verbose)
                if not _past_deadline(deadline):
                    out.e_disp = d4_energy(d4_mol, disp, d4_params)
            except Exception as exc:  # noqa: BLE001
                # Fail closed means the point has NO energy. Clearing `converged`
                # alone is not enough: `energy` is derived from e_ks, so the caller
                # would still read a number -- with the whole dispersion term
                # silently dropped, which is exactly the bug this guard exists for.
                out.d4_ok = False
                out.converged = False
                out.e_ks = None
                out.error = f"D4 failed: {type(exc).__name__}: {exc}"[:200]
        if _past_deadline(deadline):
            out.timed_out = True
        if out.timed_out:
            out.converged = False
            out.e_ks = None
            out.error = "wall-clock cap reached before the complete point finished"
        out.wall_sec = time.perf_counter() - t0
    return out
