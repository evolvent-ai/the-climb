"""Pointwise libxc evaluations using only density, gradient, and kinetic density.

The cached objects hold immutable functional definitions.  No SCF information is
used, and no reduction across quadrature points enters any returned value.
"""
from functools import lru_cache


@lru_cache(None)
def _gpu_functional(number, polarized, parameters=()):
    from gpu4pyscf.dft.libxc import XCfun, _libxc
    result = XCfun(number, 'polarized' if polarized else 'unpolarized')
    if parameters:
        import ctypes
        _libxc.xc_func_set_ext_params.argtypes = [ctypes.c_void_p,
                                                ctypes.POINTER(ctypes.c_double)]
        values = (ctypes.c_double * len(parameters))(*parameters)
        _libxc.xc_func_set_ext_params(result.xc_func, values)
    return result


@lru_cache(None)
def _cpu_functional(number, polarized, parameters=()):
    import ctypes
    from pyscf.dft import libxc
    lib = libxc._itrf
    lib.xc_func_alloc.restype = ctypes.c_void_p
    lib.xc_func_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.xc_mgga_exc_vxc.argtypes = [ctypes.c_void_p, ctypes.c_size_t] + [ctypes.c_void_p] * 9
    ptr = lib.xc_func_alloc()
    if lib.xc_func_init(ptr, number, 2 if polarized else 1):
        raise ValueError('Cannot initialize local functional %s' % number)
    if parameters:
        lib.xc_func_set_ext_params.argtypes = [ctypes.c_void_p,
                                              ctypes.POINTER(ctypes.c_double)]
        values = (ctypes.c_double * len(parameters))(*parameters)
        lib.xc_func_set_ext_params(ptr, values)
    return lib, ptr


def evaluate_local(number, rho, sigma, tau, *, spin_polarized, xp, parameters=()):
    """Return libxc's per-particle energy and per-volume first derivatives."""
    rho = xp.ascontiguousarray(rho, dtype=xp.float64)
    sigma = xp.ascontiguousarray(sigma, dtype=xp.float64)
    tau = xp.ascontiguousarray(tau, dtype=xp.float64)
    lapl = xp.zeros_like(rho)
    if xp.__name__ == 'cupy':
        out = _gpu_functional(int(number), bool(spin_polarized), tuple(parameters)).compute(
            {'rho': rho, 'sigma': sigma, 'tau': tau, 'lapl': lapl},
            do_exc=True, do_vxc=True)
        return (out['zk'].reshape(-1), out['vrho'].reshape(rho.shape),
                out['vsigma'].reshape(sigma.shape), out['vtau'].reshape(tau.shape))
    lib, ptr = _cpu_functional(int(number), bool(spin_polarized), tuple(parameters))
    exc = xp.empty(rho.shape[0], dtype=xp.float64)
    vrho, vsigma, vtau = xp.empty_like(rho), xp.empty_like(sigma), xp.empty_like(tau)
    vlapl = xp.empty_like(rho)
    lib.xc_mgga_exc_vxc(ptr, rho.shape[0], rho.ctypes.data, sigma.ctypes.data,
                        lapl.ctypes.data, tau.ctypes.data, exc.ctypes.data,
                        vrho.ctypes.data, vsigma.ctypes.data, vlapl.ctypes.data,
                        vtau.ctypes.data)
    return exc, vrho, vsigma, vtau


def evaluate_sum(numbers, rho, sigma, tau, *, spin_polarized, xp):
    result = None
    for number in numbers:
        value = evaluate_local(number, rho, sigma, tau,
                               spin_polarized=spin_polarized, xp=xp)
        result = value if result is None else tuple(a + b for a, b in zip(result, value))
    return result
