"""Small pointwise correction for spin-polarized iso-orbital regions."""
from functools import lru_cache
_CX=.7385587663820224
_CT=.3*(6*3.141592653589793**2)**(2./3.)
_GAMMA=.004
_ETA=.001
# Powers of reduced gradient, Pauli coordinate, spin polarization, density damping.
TERMS=((0,0,2,0),(1,0,2,0),(2,0,2,0),(0,1,2,0),(1,1,2,0),
       (0,2,2,0),(0,0,4,0),(1,0,4,0),(0,0,2,1),(1,0,2,1))


def _coordinates(ra,rb,saa,sab,sbb,ta,tb,xp):
    na=xp.maximum(ra,0.);nb=xp.maximum(rb,0.)
    n=na+nb;ns=n+1e-30
    sigraw=saa+2*sab+sbb
    sig=xp.maximum(sigraw,0.);kin=xp.maximum(ta+tb,0.)
    T=_CT*((na+1e-30)**(5./3.)+(nb+1e-30)**(5./3.))
    W=sig/(8*ns);den=T+_ETA*W
    a=xp.clip((kin-W)/den,-32.,32.)
    ds=ns**(8./3.)+_GAMMA*sig;u=_GAMMA*sig/ds
    z=(na-nb)/ns
    h=1/(1+(ns/.05)**(1./3.))
    return na,nb,n,ns,sigraw,kin,T,W,den,a,ds,u,z,h


def energy_basis(rho,sigma,tau,*,xp):
    na,nb,n,ns,sigraw,kin,T,W,den,a,ds,u,z,h=_coordinates(rho[:,0],rho[:,1],sigma[:,0],sigma[:,1],sigma[:,2],tau[:,0],tau[:,1],xp)
    q=(1-a)**2*xp.exp(-a*a)
    return xp.stack([-_CX*n**(4./3.)*q*u**i*a**j*z**p*h**k for i,j,p,k in TERMS],axis=-1)


def _evaluate(ra,rb,saa,sab,sbb,ta,tb,coefficients,xp):
    na,nb,n,ns,sigraw,kin,T,W,den,a,ds,u,z,h=_coordinates(ra,rb,saa,sab,sbb,ta,tb,xp)
    exp=xp.exp(-a*a);q=(1-a)**2*exp;qa=-2*(1-a)*exp-2*a*q
    f=n*0.;fu=n*0.;fa=n*0.;fz=n*0.;fh=n*0.
    for c,(i,j,p,k) in zip(coefficients,TERMS):
        if c:
            up=u**i;ap=a**j;zp=z**p;hp=h**k
            f=f+c*up*ap*zp*hp*q
            if i:fu=fu+c*i*u**(i-1)*ap*zp*hp*q
            fa=fa+c*up*zp*hp*(ap*qa+(j*a**(j-1)*q if j else 0.))
            fz=fz+c*p*up*ap*z**(p-1)*hp*q
            if k:fh=fh+c*up*ap*zp*q
    n13=n**(1./3.);n43=n*n13
    e=-_CX*n43*f
    dr=-_CX*((4./3.)*n13*f+n43*(-(8./3.)*u*(1-u)*fu/ns+fa*(1+_ETA*a)*W/(ns*den)-fh*h*(1-h)/(3*ns)))
    dT=_CX*n43*fa*a/den
    dz=-_CX*n43*fz/ns
    va=dr+dT*(5./3.)*_CT*(na+1e-30)**(2./3.)+dz*(1-z)
    vb=dr+dT*(5./3.)*_CT*(nb+1e-30)**(2./3.)-dz*(1+z)
    dsig=-_CX*n43*(fu*_GAMMA*ns**(8./3.)/(ds*ds)-fa*(1+_ETA*a)/(8*ns*den))
    dt=-_CX*n43*fa/den
    return e,xp.where(ra>=0,va,0.),xp.where(rb>=0,vb,0.),xp.where(sigraw>=0,dsig,0.),xp.where(ta+tb>=0,dt,0.)


@lru_cache(None)
def _evaluator(coefficients,xp):
    def f(ra,rb,saa,sab,sbb,ta,tb):return _evaluate(ra,rb,saa,sab,sbb,ta,tb,coefficients,xp)
    return xp.fuse(kernel_name="spin_iso_orbital_correction")(f) if xp.__name__=="cupy" else f


def correction(rho,sigma,tau,*,coefficients,spin_polarized,xp):
    if not spin_polarized:return xp.zeros_like(rho),xp.zeros_like(rho),xp.zeros_like(rho),xp.zeros_like(rho)
    e,a,b,s,t=_evaluator(tuple(coefficients),xp)(rho[:,0],rho[:,1],sigma[:,0],sigma[:,1],sigma[:,2],tau[:,0],tau[:,1])
    exc=e/xp.maximum(xp.sum(rho,axis=1),1e-300)
    return exc,xp.stack([a,b],axis=-1),xp.stack([s,2*s,s],axis=-1),xp.stack([t,t],axis=-1)
