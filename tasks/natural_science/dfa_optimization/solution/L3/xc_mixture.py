"""Pointwise weighted libxc terms with shared inputs and fused array sums."""
from functools import lru_cache
from local_xc import _gpu_functional,evaluate_local


@lru_cache(None)
def _weighted_sum(weights,xp):
    def add(*arrays):
        value=weights[0]*arrays[0]
        for w,a in zip(weights[1:],arrays[1:]):
            value=value+w*a
        return value
    return xp.fuse(kernel_name='weighted_local_xc')(add) if xp.__name__=='cupy' else add


def evaluate_mixture(components,rho,sigma,tau,*,spin_polarized,xp,
                     return_components=False):
    values=[]
    if xp.__name__=='cupy':
        r=xp.ascontiguousarray(rho,dtype=xp.float64)
        s=xp.ascontiguousarray(sigma,dtype=xp.float64)
        t=xp.ascontiguousarray(tau,dtype=xp.float64)
        inp={'rho':r,'sigma':s,'tau':t,'lapl':xp.zeros_like(r)}
        for number,weight,parameters in components:
            o=_gpu_functional(number,bool(spin_polarized),tuple(parameters)).compute(inp,do_exc=True,do_vxc=True)
            values.append((o['zk'].reshape(-1),o['vrho'].reshape(rho.shape),o['vsigma'].reshape(sigma.shape),o['vtau'].reshape(tau.shape)))
    else:
        values=[evaluate_local(number,rho,sigma,tau,spin_polarized=spin_polarized,xp=xp,parameters=parameters) for number,weight,parameters in components]
    add=_weighted_sum(tuple(c[1] for c in components),xp)
    result=tuple(add(*(v[i] for v in values)) for i in range(4))
    return (result,values) if return_components else result
