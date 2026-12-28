"""Strict-ladder private generator; roots and parameter draws remain grader-only."""
from __future__ import annotations
import hashlib, json, math
from collections.abc import Iterator
import numpy as np

PANEL_VERSION="frontierstats-hdci-strict-heavy-mar-private-v3"; SCIENTIFIC_LEVEL=3
REFERENCE_WIDTH_SOURCE="analytic_review_proxy_v3"; REFERENCE_WIDTH_METHOD_VERSION="not_frozen_review_only"
STRATA=("toeplitz_low","toeplitz_high","signed_toeplitz","block_low_rank_free","rademacher_correlated","bounded_skewed")
SCALES=("small","medium","large"); VARIANT_MODES=("student_t_df_5_5","student_t_df_7","symmetric_pareto_shape_5_5","skew_t_df_5_5")
VARIANTS_PER_STRATUM=len(VARIANT_MODES)
FAMILY_DEFINITIONS=tuple({"family_id":f"{s}:{m}","stratum":s,"variant":v,"tail_class":m} for s in STRATA for v,m in enumerate(VARIANT_MODES))
HIDDEN_FAMILY_COUNT=len(FAMILY_DEFINITIONS); FAMILY_DEFINITION_SHA256=hashlib.sha256(json.dumps(FAMILY_DEFINITIONS,sort_keys=True,separators=(",",":")).encode()).hexdigest()
TARGET_COUNT=6; SCREEN_REPS_PER_STRATUM=200; FINAL_REPS_PER_STRATUM=2000; REFERENCE_REPS_PER_STRATUM=4000
LOOP_TEST_REPS_PER_STRATUM=2; LOOP_TEST_STRATA=STRATA; STABILITY_DATASETS_PER_STRATUM=4; STABILITY_SEEDS_PER_DATASET=3
MAR_PROPENSITY_FLOOR=.35; FINITE_MOMENT_ORDER=4.25
SIGNAL_BANDS=("below","boundary","above"); N_RANGE=(128,192); P_RANGE=(256,480); SPARSITY_RANGE=(8,12)
MODEL_FAMILIES=("linear",); DEPENDENCE_KINDS=("iid",); CONTRAST_SUPPORT_MAX=3
TAIL_CLASSES=VARIANT_MODES
_SCALE_SPEC={"small":((176,193),(256,321),(8,10)),"medium":((152,177),(320,401),(9,11)),"large":((128,153),(400,481),(10,13))}

def _case_seed(root:int,family:str|int,rep:int,purpose:str)->int:
    payload=f"{PANEL_VERSION}:{root:064x}:{purpose}:{family}:{rep}".encode(); return int.from_bytes(hashlib.sha256(payload).digest()[:8],"big")%(2**63)

def _unit_t(rng,df,shape): return rng.standard_t(df,size=shape)/math.sqrt(df/(df-2.))

def _symmetric_pareto(rng,shape,size):
    magnitude=(rng.pareto(shape,size=size)+1.)*math.sqrt((shape-2.)/shape)
    return rng.choice((-1.,1.),size=size)*magnitude

def _skew_t(rng,df,size):
    raw=_unit_t(rng,df,size); expected=(2*math.sqrt(df)*math.gamma((df+1.)/2.))/((df-1.)*math.sqrt(math.pi)*math.gamma(df/2.))/math.sqrt(df/(df-2.))
    return (raw+.18*(np.abs(raw)-expected))/1.02

def _innovations(rng,n,p,stratum,variant):
    if SCIENTIFIC_LEVEL==3:
        if variant==0: return _unit_t(rng,5.5,(n,p))
        if variant==1: return _unit_t(rng,7.,(n,p))
        if variant==2: return _symmetric_pareto(rng,5.5,(n,p))
        return _skew_t(rng,5.5,(n,p))
    if stratum=="rademacher_correlated": return rng.choice((-1.,1.),size=(n,p))
    if stratum=="bounded_skewed": return (rng.beta(2.,5.,size=(n,p))-2./7.)/math.sqrt(10./392.)
    return rng.normal(size=(n,p))

def _design(rng,n,p,stratum,variant):
    innovations=_innovations(rng,n,p,stratum,variant); rho={"toeplitz_low":.16,"toeplitz_high":.52,"signed_toeplitz":.38,"block_low_rank_free":.20,"rademacher_correlated":.32,"bounded_skewed":.26}[stratum]; rho*= (.90,1.,1.07,.96)[variant]; x=innovations.copy()
    for j in range(1,p):
        signed=-rho if stratum=="signed_toeplitz" and j%5==0 else rho; x[:,j]=signed*x[:,j-1]+math.sqrt(1-rho*rho)*innovations[:,j]
    if stratum=="block_low_rank_free":
        for start in range(0,p,14):
            shock=_innovations(rng,n,1,"toeplitz_low",variant); x[:,start:start+14]=(x[:,start:start+14]+.30*shock)/math.sqrt(1+.30**2)
    return x

def _missing(rng,complete,stratum,variant):
    if SCIENTIFIC_LEVEL==1: return complete,np.ones_like(complete,dtype=bool),1.
    a=np.clip(complete[:,:3],-2.5,2.5); score=(.42+.04*variant)*a[:,0]-(.30+.03*variant)*a[:,1]+.16*a[:,2]
    if stratum in ("signed_toeplitz","bounded_skewed"): score+=.12*a[:,2]**2
    base=.66-.035*variant-(.08 if stratum=="toeplitz_high" else 0.)
    propensity=np.clip(base+.17*np.tanh(score)[:,None]+rng.uniform(-.08,.08,complete.shape[1])[None,:],.35,.97); propensity[:,:3]=1.; observed=rng.random(complete.shape)<propensity
    return np.where(observed,complete,0.),observed,float(propensity.min())

def generate_case(seed:int,stratum:str,scale:str|None=None,variant:int=0,signal_band:str="boundary"):
    if stratum not in STRATA or not 0<=variant<VARIANTS_PER_STRATUM: raise ValueError("unknown hidden family")
    rng=np.random.default_rng(seed); scale=scale or SCALES[int(rng.integers(0,3))]
    if scale not in _SCALE_SPEC or signal_band not in ("below","boundary","above"): raise ValueError("unknown scale or signal band")
    (nl,nh),(pl,ph),(sl,sh)=_SCALE_SPEC[scale]; n,p,s=int(rng.integers(nl,nh)),int(rng.integers(pl,ph)),int(rng.integers(sl,sh)); complete=_design(rng,n,p,stratum,variant)
    chosen=rng.choice(np.arange(3,p),size=s,replace=False); beta=np.zeros(p); beta[chosen[:3]]=rng.choice((-1.,1.),3)*rng.uniform(.22,.41,3); amp={"below":.72,"boundary":1.,"above":1.38}[signal_band]*math.sqrt(math.log(p)/n); beta[chosen[3:6]]=rng.choice((-1.,1.),3)*amp
    if s>6: beta[chosen[6:s]]=rng.choice((-1.,1.),s-6)*rng.uniform(.17,.35,s-6)
    contrasts=[{"indices":[int(chosen[0])],"weights":[1.]},{"indices":[int(chosen[1])],"weights":[1.]},{"indices":[int(chosen[2])],"weights":[1.]},{"indices":[int(chosen[3])],"weights":[1.]},{"indices":[int(chosen[4]),int(chosen[6])],"weights":[1.,(-.45,-.6,-.72,.52)[variant]]},{"indices":[int(chosen[5]),int(chosen[7]),int(chosen[0])],"weights":list(((1.,-.5,.35),(.8,.55,-.4),(1.,-.72,.22),(.72,-.42,-.55))[variant])}]; matrix=np.zeros((6,p))
    for row,c in enumerate(contrasts): matrix[row,c["indices"]]=c["weights"]
    assert np.count_nonzero(beta)==s
    if SCIENTIFIC_LEVEL==3:
        if variant==0: noise=_unit_t(rng,5.5,(n,))
        elif variant==1: noise=_unit_t(rng,7.,(n,))
        elif variant==2: noise=_symmetric_pareto(rng,5.5,(n,))
        else: noise=_skew_t(rng,5.5,(n,))
    elif variant==1: noise=rng.choice((-1.,1.),n)
    elif variant==2: noise=(rng.beta(2.,3.,n)-.4)/math.sqrt(.04)
    else: noise=rng.normal(size=n)
    sigma=float(rng.uniform(.78,1.18)); row_scale=1. if variant!=3 else .78+.22*np.minimum(np.abs(complete[:,0]),2.); y=complete@beta+sigma*row_scale*noise; x,observed,floor=_missing(rng,complete,stratum,variant); miss=1.-float(observed.mean()); critical={1:2.72,2:2.98,3:3.24}[SCIENTIFIC_LEVEL]
    widths=2.*critical*sigma*(1.+(.9 if SCIENTIFIC_LEVEL==2 else 1.05)*miss)*np.sqrt(np.sum(matrix**2,axis=1))/math.sqrt(n)
    instance={"x":x.tolist(),"observed":observed.astype(int).tolist(),"y":y.tolist(),"model_family":"linear","contrasts":contrasts,"dependence":{"kind":"iid","groups":list(range(n))},"alpha":.05}
    truth={"stratum":stratum,"family_id":f"{stratum}:{VARIANT_MODES[variant]}","scale":scale,"signal_band":signal_band,"model_family":"linear","factor_count":0,"sparsity":s,"propensity_floor":floor,"finite_moment_order":FINITE_MOMENT_ORDER,"tail_class":VARIANT_MODES[variant],"structural_variant":VARIANT_MODES[variant],"target_values":(matrix@beta).tolist(),"reference_width":widths.tolist(),"local_alternative":[False,False,False,True,True,True],"stability_only":False}
    return instance,truth

def iter_suite(root_seed:int,reps_per_stratum:int,strata:tuple[str,...]=STRATA,*,start:int=0,purpose:str="final")->Iterator[dict]:
    if root_seed<0 or reps_per_stratum<1 or start<0 or not strata: raise ValueError("invalid suite arguments")
    descriptors=[(f,r) for f in strata for r in range(start,start+reps_per_stratum)]; order=np.random.default_rng(_case_seed(root_seed,"order",start,purpose)); order.shuffle(descriptors)
    for family,rep in descriptors:
        scale=SCALES[rep%3]; variant=rep%VARIANTS_PER_STRATUM; band=("below","boundary","above")[(rep//(3*VARIANTS_PER_STRATUM))%3]; seed=_case_seed(root_seed,family,rep,purpose); instance,truth=generate_case(seed,family,scale,variant,band); truth["dataset_id"]=f"{family}:{scale}:{rep}"
        yield {"instance":instance,"truth":truth,"candidate_seed":_case_seed(root_seed,family,rep,"candidate")%(2**31)}

def screen_suite(root_seed:int): return iter_suite(root_seed,SCREEN_REPS_PER_STRATUM,purpose="final")
def confirm_suite(root_seed:int): return iter_suite(root_seed,FINAL_REPS_PER_STRATUM-SCREEN_REPS_PER_STRATUM,start=SCREEN_REPS_PER_STRATUM,purpose="final")
def final_suite(root_seed:int): return iter_suite(root_seed,FINAL_REPS_PER_STRATUM,purpose="final")
def loop_test_suite(root_seed:int): return iter_suite(root_seed,LOOP_TEST_REPS_PER_STRATUM,LOOP_TEST_STRATA,purpose="loop-test")
def stability_suite(root_seed:int):
    for family in STRATA:
        for dataset in range(STABILITY_DATASETS_PER_STRATUM):
            variant=dataset%VARIANTS_PER_STRATUM; instance,truth=generate_case(_case_seed(root_seed,family,dataset,"stability-data"),family,SCALES[dataset%3],variant,("below","boundary","above")[dataset%3]); truth["dataset_id"]=f"stability:{family}:{dataset}"; truth["stability_only"]=True
            for candidate_index in range(STABILITY_SEEDS_PER_DATASET): yield {"instance":instance,"truth":dict(truth),"candidate_seed":_case_seed(root_seed,family,candidate_index,f"stability-{dataset}")%(2**31)}
def build_suite(root_seed:int,reps_per_stratum:int)->list[dict]: return list(iter_suite(root_seed,reps_per_stratum))
def panel_fingerprint(root_seed:int,purpose:str)->str: return hashlib.sha256(f"{PANEL_VERSION}:{FAMILY_DEFINITION_SHA256}:{purpose}:{root_seed:064x}".encode()).hexdigest()
