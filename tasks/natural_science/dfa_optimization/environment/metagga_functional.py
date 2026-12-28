"""THE SUBMISSION. Replace the body of `exchange_correlation` with your functional.

This starter is the local spin-density approximation (LSDA): Slater exchange plus
the VWN5 correlation parameterisation. It uses none of the gradient or
kinetic-energy information it is handed, which is exactly the headroom you are
being asked to close.

===========================================================================
THE CONTRACT
===========================================================================

    exchange_correlation(rho, sigma, tau, *, spin_polarized, xp)
        -> (exc, vrho, vsigma, vtau)

is called on every batch of quadrature points, on every SCF iteration, for
every molecule. At each point, the functional must depend only on the local
rho, sigma and tau values, with no dependence on other quadrature points.

INPUTS -- all float64 arrays over `N` grid points, on the GPU.

    spin_polarized = True                  spin_polarized = False
    ------------------------------------   ------------------------------------
    rho    (N, 2)  n_a, n_b                rho    (N,)  n
    sigma  (N, 3)  |grad n_a|^2,           sigma  (N,)  |grad n|^2
                   grad n_a . grad n_b,
                   |grad n_b|^2
    tau    (N, 2)  tau_a, tau_b            tau    (N,)  tau

    tau is the POSITIVE-DEFINITE kinetic energy density,
    tau_s = (1/2) sum_i^occ |grad psi_i,s|^2  (no factor-of-two convention change).

    Every calculation in this task runs UNRESTRICTED, so `spin_polarized=True` is
    the case that matters; the unpolarized branch is exercised only if you call
    the function yourself.

OUTPUTS -- same leading dimension `N`.

    exc     (N,)                   energy density PER PARTICLE
    vrho    (N, 2) or (N,)         d(n * exc) / d(n_s)
    vsigma  (N, 3) or (N,)         d(n * exc) / d(sigma_ss')
    vtau    (N, 2) or (N,)         d(n * exc) / d(tau_s)

    exc is per particle, so the exchange-correlation energy is
        E_xc = sum_g w_g * (n_a + n_b)_g * exc_g
    while vrho/vsigma/vtau are derivatives of the energy density PER VOLUME
    (n * exc). This is the libxc convention: zk, vrho, vsigma, vtau.

    The three potential arrays must be CONSISTENT with exc. They are what enters
    the Kohn-Sham matrix, so an inconsistent set does not merely lose accuracy --
    the SCF minimises a different functional than the one you are scored on, and
    the grader measures that inconsistency directly.

`xp` is the array module the inputs live in (`cupy` under the grader). Write your
math against it rather than importing numpy directly, and the same source runs on
CPU for your own unit tests.

===========================================================================
WHAT IS AND IS NOT ALLOWED
===========================================================================

Allowed: any closed-form dependence on rho, sigma and tau, with any number of
parameters you fit yourself; helper .py files next to this one; any pure-function
numerics (special functions, series, splines) you can express on these three
inputs.

Not permitted: orbitals, the density matrix, atomic positions or identities,
molecular charge or spin, exact exchange, any nonlocal or long-range term, any
per-molecule branching. These are scientific submission rules; the function
signature describes the allowed inputs, not an isolation boundary.

Numerical robustness is part of the job. This function is evaluated at densities
spanning ~30 orders of magnitude, including the vacuum tail where n -> 0 and
sigma/n^(8/3) diverges. A functional that returns NaN, Inf, or a discontinuous
potential anywhere in that range will not converge, and a single-point failure
propagates to every energy difference that touches it.

===========================================================================
OPTIONAL: DISPERSION RE-DAMPING
===========================================================================

If you also define

    def get_d4_parameters() -> dict

returning a subset of {"s6","s8","s9","a1","a2","alp"}, the DFT-D4 dispersion
correction added on top of your self-consistent energy will use those damping
parameters instead of being switched off. Omit the function (or return None) and
no dispersion term is added at all. The correction is a fixed post-hoc additive
term; it never enters the SCF.
"""

from __future__ import annotations

# --- Slater exchange -------------------------------------------------------
# E_x = -C_X * sum_s integral (2 n_s)^(4/3) / 2 ,  C_X = (3/4) (3/pi)^(1/3)
_CX = 0.7385587663820224058842300326808360    # (3/4) * (3/pi)^(1/3)

# --- VWN5 correlation ------------------------------------------------------
# Vosko, Wilk & Nusair, Can. J. Phys. 58, 1200 (1980), fit V (their table 5).
# Each triple is (A, x0, b, c) for the paramagnetic, ferromagnetic and
# spin-stiffness branches respectively.
_VWN_PARA = (0.0310907, -0.10498, 3.72744, 12.9352)
_VWN_FERRO = (0.01554535, -0.32500, 7.06042, 18.0578)
_VWN_ALPHA = (-1.0 / (6.0 * 3.14159265358979323846 ** 2), -0.0047584, 1.13107, 13.0045)

_FPP0 = 4.0 / (9.0 * (2.0 ** (1.0 / 3.0) - 1.0))   # f''(0)
_FDEN = 2.0 ** (4.0 / 3.0) - 2.0                    # normalisation of f(zeta)

# Below this density a point contributes nothing and the parameterisations
# underflow; clamping keeps the vacuum tail finite instead of NaN.
_TINY = 1.0e-30


def _vwn_branch(x, params, xp):
    """VWN's fitted form and its derivative with respect to x = sqrt(r_s).

    eps(x) = A [ ln(x^2/X) + (2b/Q) atan(Q/(2x+b))
                 - (b x0 / X0) ( ln((x-x0)^2/X) + (2(b+2x0)/Q) atan(Q/(2x+b)) ) ]
    with X = x^2 + b x + c, X0 = X(x0), Q = sqrt(4c - b^2).

    The derivative simplifies because (2x+b)^2 + Q^2 = 4X exactly:
    d eps/dx = A [ 2/x - 2(x+b)/X - (b x0/X0)( 2/(x-x0) - 2(x+b+x0)/X ) ].
    """
    A, x0, b, c = params
    X = x * x + b * x + c
    X0 = x0 * x0 + b * x0 + c
    Q = (4.0 * c - b * b) ** 0.5
    atan = xp.arctan(Q / (2.0 * x + b))
    bx0 = b * x0 / X0

    eps = A * (xp.log(x * x / X) + (2.0 * b / Q) * atan
               - bx0 * (xp.log((x - x0) ** 2 / X) + (2.0 * (b + 2.0 * x0) / Q) * atan))
    deps = A * (2.0 / x - 2.0 * (x + b) / X
                - bx0 * (2.0 / (x - x0) - 2.0 * (x + b + x0) / X))
    return eps, deps


def _lsda(rho_a, rho_b, xp):
    """LSDA exchange + VWN5 correlation. Returns (exc_per_particle, v_a, v_b)."""
    na = xp.maximum(rho_a, _TINY)
    nb = xp.maximum(rho_b, _TINY)
    n = na + nb

    # --- Slater exchange. Energy per volume, then its two spin derivatives.
    ex_dens = -0.5 * _CX * ((2.0 * na) ** (4.0 / 3.0) + (2.0 * nb) ** (4.0 / 3.0))
    vx_a = -(4.0 / 3.0) * _CX * (2.0 * na) ** (1.0 / 3.0)
    vx_b = -(4.0 / 3.0) * _CX * (2.0 * nb) ** (1.0 / 3.0)

    # --- VWN5 correlation. x = sqrt(r_s), zeta = spin polarisation.
    x = (3.0 / (4.0 * 3.14159265358979323846 * n)) ** (1.0 / 6.0)
    zeta = xp.clip((na - nb) / n, -1.0 + 1e-14, 1.0 - 1e-14)

    ep, dep = _vwn_branch(x, _VWN_PARA, xp)
    ef, def_ = _vwn_branch(x, _VWN_FERRO, xp)
    ea, dea = _vwn_branch(x, _VWN_ALPHA, xp)

    z4 = zeta ** 4
    f = ((1.0 + zeta) ** (4.0 / 3.0) + (1.0 - zeta) ** (4.0 / 3.0) - 2.0) / _FDEN
    fp = (4.0 / 3.0) * ((1.0 + zeta) ** (1.0 / 3.0) - (1.0 - zeta) ** (1.0 / 3.0)) / _FDEN

    ec = ep + ea * (f / _FPP0) * (1.0 - z4) + (ef - ep) * f * z4
    dec_dx = dep + dea * (f / _FPP0) * (1.0 - z4) + (def_ - dep) * f * z4
    dec_dz = (ea / _FPP0) * (fp * (1.0 - z4) - 4.0 * zeta ** 3 * f) \
        + (ef - ep) * (fp * z4 + 4.0 * zeta ** 3 * f)

    # d/dn_s of (n * ec):  x depends on n only, zeta on the spin difference.
    common = ec - (x / 6.0) * dec_dx
    vc_a = common + (1.0 - zeta) * dec_dz
    vc_b = common - (1.0 + zeta) * dec_dz

    exc = (ex_dens / n) + ec
    return exc, vx_a + vc_a, vx_b + vc_b


def exchange_correlation(rho, sigma, tau, *, spin_polarized, xp):
    """LSDA starter. `sigma` and `tau` are received and deliberately unused."""
    if spin_polarized:
        na, nb = rho[:, 0], rho[:, 1]
        exc, va, vb = _lsda(na, nb, xp)
        vrho = xp.stack([va, vb], axis=-1)
        vsigma = xp.zeros((rho.shape[0], 3), dtype=rho.dtype)
        vtau = xp.zeros((rho.shape[0], 2), dtype=rho.dtype)
    else:
        half = 0.5 * rho
        exc, va, _ = _lsda(half, half, xp)
        vrho = va
        vsigma = xp.zeros_like(rho)
        vtau = xp.zeros_like(rho)
    return exc, vrho, vsigma, vtau


def get_d4_parameters():
    """No dispersion correction for the starter (LSDA has no published D4 fit)."""
    return None
