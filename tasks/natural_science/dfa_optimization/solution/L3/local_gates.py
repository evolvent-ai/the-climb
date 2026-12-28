"""Differentiable local mixing of semilocal energy densities."""
from functools import lru_cache

_CT = .3*(6*3.141592653589793**2)**(2./3.)


def _gate(ra,rb,saa,sab,sbb,ta,tb,kind,coefficient,xp):
    na=xp.maximum(ra,0.); nb=xp.maximum(rb,0.); n=na+nb+1e-30
    sigraw=saa+2*sab+sbb; sig=xp.maximum(sigraw,0.)
    kinraw=ta+tb; kin=xp.maximum(kinraw,0.)
    T=_CT*((na+1e-30)**(5./3.)+(nb+1e-30)**(5./3.))
    W=sig/(8*n); den=T+.001*W
    raw=(kin-W)/den; a=xp.clip(raw,-32.,32.)
    if kind.startswith('valence'):
        exp=xp.exp(1-a*a); q=a*a*exp
        qa=2*a*(1-a*a)*exp
        kind='iso_h' if kind.endswith('_h') else 'iso'
    elif kind.startswith('flat_'):
        exp=xp.exp(-2*a*a); q=(1-a*a)**2*exp
        qa=-4*a*(1-a*a)*exp-4*a*q
        kind=kind[5:]
    else:
        exp=xp.exp(-a*a); q=(1-a)**2*exp
        qa=-2*(1-a)*exp-2*a*q
    qa=xp.where(xp.abs(raw)<32.,qa,0.)
    h=1/(1+(n/.05)**(1./3.))
    if kind=='iso_h':
        qn=-q*h*(1-h)/(3*n); q=q*h; qa=qa*h
    elif kind=='iso':
        qn=n*0.
    else:
        raise ValueError('Unknown local mixing gate')
    an=(1+.001*a)*W/(n*den)
    ar=an-a*(5./3.)*_CT*(na+1e-30)**(2./3.)/den
    br=an-a*(5./3.)*_CT*(nb+1e-30)**(2./3.)/den
    ds=-(1+.001*a)/(8*n*den)
    return (coefficient*q,
            coefficient*xp.where(ra>=0,qn+qa*ar,0.),
            coefficient*xp.where(rb>=0,qn+qa*br,0.),
            coefficient*xp.where(sigraw>=0,qa*ds,0.),
            coefficient*xp.where(kinraw>=0,qa/den,0.))


@lru_cache(None)
def _evaluator(kind,coefficient,xp):
    def f(ra,rb,saa,sab,sbb,ta,tb):
        return _gate(ra,rb,saa,sab,sbb,ta,tb,kind,coefficient,xp)
    return xp.fuse(kernel_name='local_iso_orbital_gate')(f) if xp.__name__=='cupy' else f


def mix_local(base,target,rho,sigma,tau,*,kind,coefficient,spin_polarized,xp):
    """Mix energy per particle and differentiate the local mixing weight."""
    if spin_polarized:
        r,s,t=rho,sigma,tau
    else:
        r=xp.stack((rho*.5,rho*.5),axis=-1)
        s=xp.stack((sigma*.25,sigma*.25,sigma*.25),axis=-1)
        t=xp.stack((tau*.5,tau*.5),axis=-1)
    w,wa,wb,ws,wt=_evaluator(kind,coefficient,xp)(r[:,0],r[:,1],s[:,0],s[:,1],s[:,2],t[:,0],t[:,1])
    n=r.sum(axis=-1)
    d=(target[0]-base[0])*n
    if spin_polarized:
        wr=xp.stack((wa,wb),axis=-1)
        ws=xp.stack((ws,2*ws,ws),axis=-1)
        wt=xp.stack((wt,wt),axis=-1)
    else:
        wr=.5*(wa+wb)
    energy=base[0]+w*(target[0]-base[0])
    if spin_polarized:
        potentials=tuple(b+w[:,None]*(v-b)+d[:,None]*dw for b,v,dw in zip(base[1:],target[1:],(wr,ws,wt)))
    else:
        potentials=tuple(b+w*(v-b)+d*dw for b,v,dw in zip(base[1:],target[1:],(wr,ws,wt)))
    return (energy,)+potentials
