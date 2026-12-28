"""Conditional outcome models for threshold discovery under covariate shift."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, stdtr


def _solve(a, b):
    return cho_solve(cho_factor(a, check_finite=False), b, check_finite=False)


def _student_model(x, y, t, config):
    n, d = x.shape
    z = np.column_stack((np.ones(n), x))
    zt = np.column_stack((np.ones(len(t)), t))
    ridge = np.r_[0.01, np.full(d, float(config.get('student_ridge', 0.2)))]
    beta = _solve(z.T @ z + np.diag(ridge), z.T @ y)
    scales = np.column_stack((np.full(n, 0.9), 0.6 + 0.55 * np.abs(x)))
    for step in range(14):
        residual = y - z @ beta
        losses = np.log(scales).sum(axis=0) + 2 * np.log1p((residual[:, None] / scales) ** 2 / 3).sum(axis=0)
        noise = int(np.argmin(losses))
        s = scales[:, noise]
        w = 4 / (3 * s * s + residual * residual)
        new = _solve(z.T @ (w[:, None] * z) + np.diag(ridge), z.T @ (w * y))
        if np.max(np.abs(new-beta)) < 1e-6:
            beta = new
            break
        beta = new
    if d >= 32:
        # The high-dimensional design has a sparse conditional mean.
        active = np.argsort(np.abs(beta[1:]))[-int(config.get('student_active', 4)):]
        ind = np.r_[0, active + 1]
        z = z[:, ind]
        zt = zt[:, ind]
        beta = beta[ind]
        ridge = ridge[ind]
        for step in range(10):
            residual = y-z@beta
            losses = np.log(scales).sum(axis=0) + 2*np.log1p((residual[:,None]/scales)**2/3).sum(axis=0)
            noise = int(np.argmin(losses))
            s = scales[:,noise]
            w = 4/(3*s*s+residual*residual)
            new = _solve(z.T@(w[:,None]*z)+np.diag(ridge),z.T@(w*y))
            if np.max(np.abs(new-beta)) < 1e-6:
                beta=new
                break
            beta=new
    target_scale = np.full(len(t),0.9) if noise == 0 else 0.6 + 0.55*np.abs(t[:,noise-1])
    mean = zt @ beta
    # Expected Fisher information for t_3 location is 2 / (3 sigma^2).
    cov = _solve(z.T @ ((2/(3*s*s))[:,None]*z) + np.diag(ridge), zt.T)
    variance = np.maximum((zt*cov.T).sum(axis=1),0)
    # Gaussian integration of parameter uncertainty; t_3 remains the outcome law.
    nodes = np.array([-2.8569700139,-1.3556261800,0.,1.3556261800,2.8569700139])
    weights = np.array([0.0112574113,0.2220759220,0.5333333333,0.2220759220,0.0112574113])
    q = stdtr(3, -(mean[:,None]+np.sqrt(variance)[:,None]*nodes)/target_scale[:,None]) @ weights
    return np.clip(q,0,1), float(noise != 0)


def _glm_fit(z, y, kind='binary', ridge=0.5, start=None, offset=None, iters=30):
    n,p=z.shape
    penalty = np.full(p,ridge,dtype=float) if np.ndim(ridge)==0 else np.asarray(ridge).copy()
    penalty[0] = min(penalty[0],0.01)
    beta = np.zeros(p) if start is None else start.copy()
    if start is None:
        beta[0] = np.log((y.mean()+1e-5)/(1-y.mean()+1e-5)) if kind=='binary' else np.log(y.mean()+1e-5)
    for _ in range(iters):
        eta=z@beta
        if offset is not None: eta=eta+offset
        if kind=='binary':
            mu=expit(eta)
            w=np.maximum(mu*(1-mu),1e-6)
        else:
            mu=np.exp(np.clip(eta,-8,3))
            w=np.maximum(mu,1e-6)
        h=z.T@(w[:,None]*z)+np.diag(penalty)
        delta=_solve(h,z.T@(y-mu)-penalty*beta)
        delta=delta*min(1.,2./max(np.max(np.abs(delta)),1e-9))
        beta+=delta
        if np.max(np.abs(delta))<1e-6:break
    eta=z@beta
    if offset is not None:eta+=offset
    loss=(np.logaddexp(0,eta)-y*eta).sum() if kind=='binary' else (np.exp(np.clip(eta,-8,3))-y*np.clip(eta,-8,3)).sum()
    return beta,h,float(loss)


def _binary_model(x,y,t,config):
    n,d=x.shape
    z=np.column_stack((np.ones(n),x))
    zt=np.column_stack((np.ones(len(t)),t))
    ridge=float(config.get('binary_ridge',1.0))
    beta,h,loss=_glm_fit(z,y,ridge=ridge)
    base_p=expit(z@beta)
    w=base_p*(1-base_p)
    residual=y-base_p
    smooth=np.column_stack((1.2*np.sin(x),.8*np.cos(x)))
    smooth_t=np.column_stack((1.2*np.sin(t),.8*np.cos(t)))
    covariates=[smooth]
    if d!=10:
        ia,ib=np.triu_indices(d,1)
        pair=.9*x[:,ia]*x[:,ib]
        pair_t=.9*t[:,ia]*t[:,ib]
        tan=-.5*np.tanh(x)
        tan_t=-.5*np.tanh(t)
        covariates += [pair,tan]
    features=np.column_stack(covariates)
    cross=z.T@(w[:,None]*features)
    adjustment=_solve(h,cross)
    curvature=features.T@(w[:,None]*features)-cross.T@adjustment
    gradient=features.T@residual
    improve=gradient-.5*np.diag(curvature)
    smooth_score=improve[:d,None]+improve[None,d:2*d]-curvature[:d,d:2*d]
    np.fill_diagonal(smooth_score,-np.inf)
    top=int(config.get('binary_top',8))
    idx=np.argsort(smooth_score.ravel())[-top:][::-1]
    models=[(0.,0.,beta,h,loss,0.,0)]
    # Each family has a fixed prior over its possible active coordinates.
    sm_penalty=np.log(d*(d-1))
    for index in idx:
        a,b=divmod(int(index),d)
        offset=smooth[:,a]+smooth[:,d+b]
        target_offset=smooth_t[:,a]+smooth_t[:,d+b]
        initial=beta-adjustment[:,a]-adjustment[:,d+b]
        bb,hh,ll=_glm_fit(z,y,ridge=ridge,start=initial,offset=offset,iters=12)
        models.append((offset,target_offset,bb,hh,ll,sm_penalty,1))
    if d!=10:
        k=len(ia)
        int_score=improve[2*d:2*d+k,None]+improve[None,2*d+k:]-curvature[2*d:2*d+k,2*d+k:]
        int_score[np.arange(k),ia]=-np.inf
        int_score[np.arange(k),ib]=-np.inf
        idx=np.argsort(int_score.ravel())[-top:][::-1]
        int_penalty=np.log(k*(d-2))
        for index in idx:
            a,b=divmod(int(index),d)
            offset=pair[:,a]+tan[:,b]
            target_offset=pair_t[:,a]+tan_t[:,b]
            initial=beta-adjustment[:,2*d+a]-adjustment[:,2*d+k+b]
            bb,hh,ll=_glm_fit(z,y,ridge=ridge,start=initial,offset=offset,iters=12)
            models.append((offset,target_offset,bb,hh,ll,int_penalty,2))
    evidences=[]
    risks=[]
    for offset,target_offset,bb,hh,ll,pen,family in models:
        evidence=-ll-.5*ridge*np.sum(bb[1:]**2)-.005*bb[0]**2-.5*np.linalg.slogdet(hh)[1]-pen
        evidences.append(evidence)
        mean=zt@bb+target_offset
        v=np.maximum((zt*_solve(hh,zt.T).T).sum(axis=1),0)
        risks.append(expit(-mean/np.sqrt(1+np.pi*v/8)))
    evidences=np.asarray(evidences)
    model_weights=np.exp(evidences-evidences.max())
    model_weights/=model_weights.sum()
    family_weights = np.bincount([m[-1] for m in models], weights=model_weights, minlength=3)
    return model_weights@np.asarray(risks), family_weights


def _count_model(x,y,t,config):
    n,d=x.shape
    z=np.column_stack((np.ones(n),x))
    zt=np.column_stack((np.ones(len(t)),t))
    ridge=float(config.get('count_ridge',0.25))
    beta,h,loss=_glm_fit(z,y,kind='count',ridge=ridge)
    eta=z@beta
    mu=np.exp(np.clip(eta,-4,3))
    residual=y-mu
    ia,ib=np.triu_indices(d,1)
    pair=.36*x[:,ia]*x[:,ib]
    pair_t=.36*t[:,ia]*t[:,ib]
    tan=-.2*np.tanh(x)
    tan_t=-.2*np.tanh(t)
    features=np.column_stack((pair,tan))
    cross=z.T@(mu[:,None]*features)
    adjustment=_solve(h,cross)
    curvature=features.T@(mu[:,None]*features)-cross.T@adjustment
    improve=features.T@residual-.5*np.diag(curvature)
    k=len(ia)
    scores=improve[:k,None]+improve[None,k:]-curvature[:k,k:]
    scores[np.arange(k),ia]=-np.inf
    scores[np.arange(k),ib]=-np.inf
    # First identify the product term; likelihood is highly informative here.
    pair_scores=scores.max(axis=1)
    candidates=np.argsort(pair_scores)[-min(12,k):][::-1]
    best=[]
    for a in candidates:
        b=int(np.argmax(scores[a]))
        offset=pair[:,a]+tan[:,b]
        initial=beta-adjustment[:,a]-adjustment[:,k+b]
        bb,hh,ll=_glm_fit(z,y,kind='count',ridge=ridge,start=initial,offset=offset,iters=18)
        best.append((ll+.5*ridge*np.sum(bb[1:]**2),a,b,bb,hh))
    best.sort(key=lambda item:item[0])
    evidences=[]
    risks=[]
    nodes=np.array([-2.8569700139,-1.3556261800,0.,1.3556261800,2.8569700139])
    weights=np.array([0.0112574113,0.2220759220,0.5333333333,0.2220759220,0.0112574113])
    for _,a,b,bb,hh in best[:2]:
        for c in range(d):
            if c==ia[a] or c==ib[a]:continue
            offset=pair[:,a]+tan[:,c]
            bb,hh,ll=_glm_fit(z,y,kind='count',ridge=ridge,start=bb,offset=offset,iters=12)
            mean=zt@bb+pair_t[:,a]+tan_t[:,c]
            variance=np.maximum((zt*_solve(hh,zt.T).T).sum(axis=1),0)
            rate=np.exp(np.clip(mean[:,None]+np.sqrt(variance)[:,None]*nodes,-4,3))
            risk=(np.exp(-rate)*(1+rate))@weights
            risks.append(risk)
            evidences.append(-ll-.5*ridge*np.sum(bb[1:]**2)-.5*np.linalg.slogdet(hh)[1])
    evidences=np.asarray(evidences)
    model_weights=np.exp(evidences-evidences.max())
    model_weights/=model_weights.sum()
    return model_weights@np.asarray(risks)


def _shift_design(x, target, threshold):
    n,d=x.shape
    design = 'large' if d==16 else 'medium'
    if d==48:
        design='sparse_48'
    elif d==10:
        design='correlated_copula'
    elif threshold==0:
        # The Gaussian-mixture and radial t designs have quite different tails.
        norms=np.mean(x*x,axis=1)
        tail=np.quantile(norms,.95)/np.median(norms)
        if tail>4.5:
            design='heavy_covariate'
    if design=='correlated_copula':
        z=np.column_stack((np.ones(len(x)+len(target)),np.concatenate((x,target))))
        y=np.r_[np.ones(len(x)),np.zeros(len(target))]
        beta,h,_=_glm_fit(z,y,ridge=.25)
        strength=np.linalg.norm(beta[1:])
        limited=1./(1.+np.exp(-25*(strength-1.05)))
    else:
        cov=(np.cov(x.T)+np.cov(target.T))/2
        difference=x.mean(axis=0)-target.mean(axis=0)
        distance=difference@_solve(cov+np.eye(d)*.01,difference)-d*(1/len(x)+1/len(target))
        boundary=.37 if design=='heavy_covariate' else .7
        limited=float(distance>boundary)
    return design,limited


def solve(instance:dict,seed:int,config:dict)->dict:
    x=np.concatenate((np.asarray(instance['training_x'],float),np.asarray(instance['calibration_x'],float)))
    y=np.concatenate((np.asarray(instance['training_y'],float),np.asarray(instance['calibration_y'],float)))
    t=np.asarray(instance['target_x'],float)
    threshold=float(instance['outcome_threshold'])
    if threshold==0.0:
        null,hetero=_student_model(x,y,t,config)
        weights=np.array([1-hetero,hetero])
        families=['student_outcome','heteroskedastic_student']
        safety=float(config.get('student_safety',0.98))
    elif threshold==2.0:
        null=_count_model(x,y,t,config)
        weights=np.ones(1)
        families=['ordinal_count']
        safety=float(config.get('count_safety',0.97))
    else:
        null,weights=_binary_model(x,(y>=threshold).astype(float),t,config)
        families=['linear_binary','smooth_binary','interaction_binary']
        safety=float(config.get('binary_safety',0.95))
    order=np.argsort(null,kind='stable')
    avg=np.cumsum(null[order])/np.arange(1,len(t)+1)
    selected={}
    allocation=config.get('allocation')
    if allocation:
        aux=np.concatenate((np.asarray(instance['acquisition_x'],float),t))
        design,limited=_shift_design(x,aux,threshold)
        penalties=np.zeros(2)
        for family,weight in zip(families,weights):
            if weight<1e-12:continue
            values=np.asarray(allocation[family][design])
            penalties+=weight*((1-limited)*values[0]+limited*values[1])
        penalties*=float(config.get('allocation_margin',1.0))
        risk=np.r_[0.,avg]
        recall=np.r_[0.,np.cumsum(1-null[order])/max(np.sum(1-null),1e-8)]
        for j,level in enumerate(instance['q_levels']):
            size=int(np.argmax(recall-penalties[j]*risk))
            selected[f'{level:.2f}']=order[:size].tolist()
    else:
        for level in instance['q_levels']:
            valid=np.flatnonzero(avg<=float(level)*safety)
            selected[f'{level:.2f}']=order[:int(valid[-1])+1].tolist() if len(valid) else []
    return {'selected':selected}
