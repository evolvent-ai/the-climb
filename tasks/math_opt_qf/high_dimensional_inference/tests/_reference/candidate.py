"""Reference debiased Lasso with Bonferroni simultaneous intervals."""
from __future__ import annotations
import math
from statistics import NormalDist
import numpy as np

LEVEL = 3
SCIENTIFIC_LEVEL = 3

def _soft(value: float, penalty: float) -> float:
    return math.copysign(max(abs(value) - penalty, 0.0), value)

def _lasso_gram(gram: np.ndarray, score: np.ndarray, penalty: float, iterations: int = 180) -> np.ndarray:
    p = len(score); coef = np.zeros(p); fitted = np.zeros(p); diagonal = np.maximum(np.diag(gram), 1e-8)
    order = np.argsort(-np.abs(score), kind="stable")
    for _ in range(iterations):
        change = 0.0
        for j in order:
            old = coef[j]; partial = score[j] - (fitted[j] - diagonal[j] * old)
            new = _soft(float(partial), penalty) / diagonal[j]
            delta = new - old
            if delta:
                coef[j] = new; fitted += gram[:, j] * delta; change = max(change, abs(delta))
        if change < 2e-7: break
    return coef

def _propensities(raw: np.ndarray, observed: np.ndarray) -> np.ndarray:
    if SCIENTIFIC_LEVEL == 1:
        return np.ones_like(raw)
    anchors = raw[:, :3]
    scale = np.maximum(np.std(anchors, axis=0), .25)
    a = np.clip((anchors - np.mean(anchors, axis=0)) / scale, -3., 3.)
    features = np.column_stack((np.ones(len(a)), a, a[:, 0]*a[:, 1], a[:, 2]**2, np.tanh(a[:, 0]-.6*a[:, 1])))
    ridge = .08*np.eye(features.shape[1]); ridge[0, 0] = 0.
    inverse = np.linalg.pinv(features.T@features + ridge)
    fitted = features @ (inverse @ features.T @ observed.astype(float))
    return np.clip(fitted, .35, .98)

def _moments(instance: dict):
    raw = np.asarray(instance["x"], dtype=float); observed = np.asarray(instance["observed"], dtype=bool); y = np.asarray(instance["y"], dtype=float)
    if SCIENTIFIC_LEVEL == 3:
        for values in (raw,):
            med = np.median(values, axis=0); mad = np.maximum(1.4826*np.median(np.abs(values-med), axis=0), .25)
            raw = med + np.clip(values-med, -6.*mad, 6.*mad)
        ymed=float(np.median(y)); ymad=max(1.4826*float(np.median(np.abs(y-ymed))),.25); y=ymed+np.clip(y-ymed,-6.*ymad,6.*ymad)
    propensity = _propensities(raw, observed)
    weighted = observed / propensity
    center = np.sum(weighted*raw, axis=0) / np.maximum(np.sum(weighted, axis=0), 1.)
    centered = raw-center; pseudo = weighted*centered
    y_centered = y-float(np.mean(y)); n=len(y)
    gram = pseudo.T@pseudo/n
    np.fill_diagonal(gram, np.sum(weighted*centered**2, axis=0)/n)
    gram = (gram+gram.T)/2
    minimum = float(np.linalg.eigvalsh(gram)[0])
    if minimum < .015: gram += (.015-minimum)*np.eye(gram.shape[0])
    score = pseudo.T@y_centered/n
    return centered, observed, propensity, pseudo, y_centered, gram, score

def _contrast_matrix(instance: dict, p: int):
    matrix=np.zeros((len(instance["contrasts"]),p)); targets=set()
    for row, contrast in enumerate(instance["contrasts"]):
        indices=np.asarray(contrast["indices"],dtype=int); matrix[row,indices]=np.asarray(contrast["weights"],dtype=float); targets.update(int(x) for x in indices)
    return matrix, sorted(targets)

def _nodewise_direction(gram: np.ndarray, target: int, penalty: float) -> np.ndarray:
    p=len(gram); keep=np.arange(p)!=target
    gamma=_lasso_gram(gram[np.ix_(keep,keep)],gram[keep,target],penalty,140)
    direction=np.zeros(p); direction[target]=1.; direction[keep]=-gamma
    tau=float(direction@gram[:,target]); tau=max(tau,.04)
    return direction/tau

def solve(instance: dict, seed: int, config: dict) -> dict:
    del seed
    centered, observed, propensity, pseudo, y, gram, score = _moments(instance)
    n,p=pseudo.shape; contrast,targets=_contrast_matrix(instance,p)
    main_multiplier=float(config.get("main_penalty_multiplier",1.10)); node_multiplier=float(config.get("node_penalty_multiplier",1.05))
    beta=_lasso_gram(gram,score,main_multiplier*math.sqrt(math.log(p)/n),220)
    directions=np.stack([_nodewise_direction(gram,j,node_multiplier*math.sqrt(math.log(p)/n)) for j in targets])
    correction=score-gram@beta; debiased=beta[targets]+directions@correction
    target_position={column:index for index,column in enumerate(targets)}
    transform=np.zeros((len(contrast),len(targets)))
    for row in range(len(contrast)):
        for column in np.flatnonzero(contrast[row]): transform[row,target_position[int(column)]]=contrast[row,column]
    center=transform@debiased

    # Per-row corrected estimating equations. The diagonal term repairs the
    # R_j/pi_j squared-pseudo-design bias under entrywise MAR.
    linear=pseudo@beta
    diagonal_fix=observed*centered**2/propensity-pseudo**2
    moments=pseudo*y[:,None]-pseudo*linear[:,None]-diagonal_fix*beta[None,:]
    influence=moments@directions.T@transform.T
    influence-=np.mean(influence,axis=0)
    standard_error=np.sqrt(np.maximum(np.sum(influence**2,axis=0),1e-12))/n
    critical=NormalDist().inv_cdf(1.-float(instance["alpha"])/(2.*len(contrast)))
    inflation={1:1.55,2:3.50,3:3.00}[SCIENTIFIC_LEVEL] * {1:1.12,2:1.06,3:1.00}[LEVEL]
    half=critical*inflation*standard_error
    return {"lower":(center-half).tolist(),"upper":(center+half).tolist()}
