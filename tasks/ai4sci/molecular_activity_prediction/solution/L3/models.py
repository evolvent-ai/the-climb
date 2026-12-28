"""Single jointly optimized feature-fusion regressors and randomized boosting."""
from __future__ import annotations

import hashlib
import time
import numpy as np
import torch
from torch import nn

NEURAL = {"cross", "film", "softtree", "transformer"}


def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def state_digest(state):
    h = hashlib.sha256()
    for k,v in sorted(state.items()):
        a=v.detach().cpu().contiguous().numpy()
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


class CrossLayer(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.down=nn.Linear(width,rank,bias=False)
        self.up=nn.Linear(rank,width)

    def forward(self, x0, x):
        return x+x0*self.up(self.down(x))


def soft_leaf_probabilities(logits, bits):
    p=logits.sigmoid().unsqueeze(-2)
    return torch.where(bits, p, 1-p).prod(dim=-1)


class MolecularRegressor(nn.Module):
    def __init__(self, blocks, config):
        super().__init__()
        self.blocks=blocks
        self.kind=config['kind']
        width=config['width']; dropout=config['dropout']
        if self.kind not in NEURAL:
            raise ValueError('not a neural fusion model')
        if self.kind=='transformer':
            self.patches=[128 if b['name'] in {'local','global'} else 32 for b in blocks]
            self.tokens=nn.ModuleList([nn.Linear(p,width) for p in self.patches])
            count=sum((b['stop']-b['start']+p-1)//p for b,p in zip(blocks,self.patches))
            self.position=nn.Parameter(torch.randn(1,count+1,width)*0.02)
            self.cls=nn.Parameter(torch.randn(1,1,width)*0.02)
            layer=nn.TransformerEncoderLayer(width,config['heads'],width*4,dropout=dropout,
                                            activation='gelu',batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(layer,config['layers'],enable_nested_tensor=False)
            self.norm=nn.LayerNorm(width)
            self.head=nn.Linear(width,1)
            return
        self.encoders=nn.ModuleList([nn.Sequential(nn.Linear(b['stop']-b['start'],width),nn.SiLU(),nn.LayerNorm(width)) for b in blocks])
        if self.kind=='cross':
            self.project=nn.Sequential(nn.Linear(width*len(blocks),width*2),nn.LayerNorm(width*2))
            self.cross=nn.ModuleList([CrossLayer(width*2,config['rank']) for _ in range(config['layers'])])
            self.deep=nn.Sequential(nn.Linear(width*2,width*2),nn.SiLU(),nn.Dropout(dropout),nn.Linear(width*2,width*2),nn.SiLU())
            self.head=nn.Sequential(nn.LayerNorm(width*4),nn.Dropout(dropout),nn.Linear(width*4,1))
        elif self.kind=='film':
            self.chemical=[i for i,b in enumerate(blocks) if b['name'] in {'local','global'}]
            self.context=[i for i in range(len(blocks)) if i not in self.chemical]
            self.modulate=nn.Linear(width,width*2)
            self.head=nn.Sequential(nn.Linear(width*3,width*2),nn.SiLU(),nn.LayerNorm(width*2),nn.Dropout(dropout),nn.Linear(width*2,1))
        else:
            self.trees=config['trees']; self.depth=config['depth']
            self.project=nn.Sequential(nn.Linear(width*len(blocks),width),nn.SiLU(),nn.LayerNorm(width),nn.Dropout(dropout))
            self.routing=nn.Linear(width,self.trees*self.depth)
            self.log_temperature=nn.Parameter(torch.zeros(self.trees,self.depth))
            self.leaves=nn.Parameter(torch.randn(self.trees,2**self.depth)*0.1)
            self.register_buffer('bits',((torch.arange(2**self.depth)[:,None]>>torch.arange(self.depth)[None,:])&1).bool())
            self.head=nn.Linear(self.trees,1)

    def forward(self,x):
        if self.kind=='transformer':
            pieces=[]
            for block,patch,linear in zip(self.blocks,self.patches,self.tokens):
                v=x[:,block['start']:block['stop']]
                v=torch.nn.functional.pad(v,(0,(-v.shape[1])%patch))
                pieces.append(linear(v.reshape(len(v),-1,patch)))
            tokens=torch.cat([self.cls.expand(len(x),-1,-1),*pieces],dim=1)+self.position
            return self.head(self.norm(self.encoder(tokens)[:,0])).squeeze(-1)
        encoded=[m(x[:,b['start']:b['stop']]) for b,m in zip(self.blocks,self.encoders)]
        if self.kind=='cross':
            x0=self.project(torch.cat(encoded,dim=1)); current=x0
            for layer in self.cross: current=layer(x0,current)
            return self.head(torch.cat([current,self.deep(x0)],dim=1)).squeeze(-1)
        if self.kind=='film':
            chemical=torch.stack([encoded[i] for i in self.chemical]).mean(0)
            context=torch.stack([encoded[i] for i in self.context]).mean(0)
            gamma,beta=self.modulate(context).chunk(2,dim=1)
            modulated=chemical*(1+0.2*gamma.tanh())+beta
            return self.head(torch.cat([chemical,context,modulated],dim=1)).squeeze(-1)
        hidden=self.project(torch.cat(encoded,dim=1))
        logits=self.routing(hidden).reshape(-1,self.trees,self.depth)/self.log_temperature.clamp(-2,2).exp()
        values=(soft_leaf_probabilities(logits,self.bits)*self.leaves).sum(-1)
        return self.head(values).squeeze(-1)


class ExtraGradientBoosting:
    """Squared-loss stagewise boosting with random-threshold ExtraTree weak learners."""
    def __init__(self, config, seed):
        self.config=dict(config); self.seed=seed; self.estimators_=[]

    def fit(self,x,y,deadline):
        from sklearn.tree import ExtraTreeRegressor
        rng=np.random.default_rng(self.seed)
        cfg=self.config; self.initial_=float(np.mean(y)); prediction=np.full(len(y),self.initial_)
        self.history_=[]
        for step in range(cfg['n_estimators']):
            if time.monotonic()>=deadline: raise TimeoutError('randomized boosting incomplete')
            ids=rng.choice(len(y),size=max(2,int(len(y)*cfg['subsample'])),replace=False)
            tree=ExtraTreeRegressor(max_depth=cfg['max_depth'],min_samples_leaf=cfg['min_samples_leaf'],
                                    max_features=cfg['max_features'],random_state=int(rng.integers(0,2**31-1)))
            tree.fit(x[ids],(y-prediction)[ids])
            prediction+=cfg['learning_rate']*tree.predict(x)
            self.estimators_.append(tree)
            self.history_.append({'step':step+1,'train_mse_scaled':float(np.mean((y-prediction)**2))})
        return self

    def predict(self,x):
        result=np.full(len(x),self.initial_)
        for tree in self.estimators_: result+=self.config['learning_rate']*tree.predict(x)
        return result
