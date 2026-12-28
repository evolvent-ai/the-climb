"""Fresh fits for the frozen 17-method fusion panel; only final states are exported."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import features

PROTOCOL='blind_train_final_v1'
NEURAL={'cross','film','softtree','transformer'}


def prepare(train_csv,out_dir,seed,config):
    if config['train']['checkpoint']!='final' or config['train']['observation_weighting']!='uniform':
        raise ValueError('only uniform training and final checkpoints allowed')
    features.prepare_data(train_csv,out_dir,config)


def fit_neural(arrays,manifest,out,seed,config,deadline):
    import torch
    import models
    cfg=config['train']; torch.set_num_threads(cfg['threads']); torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False; torch.backends.mha.set_fastpath_enabled(False)
    device=cfg['device']
    if device=='cuda':
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise ValueError('exactly one GPU required')
        device='cuda:0'
    model=models.MolecularRegressor(manifest['blocks'],config['model'])
    initial=models.cpu_state(model); model.to(device)
    x=torch.as_tensor(arrays['train_x'],device=device,dtype=torch.float32)
    y=torch.as_tensor(arrays['train_y'],device=device,dtype=torch.float32)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    epochs=cfg['epochs']; batch=cfg['batch_size']; maximum=epochs*math.ceil(len(y)/batch)
    warmup=max(1,round(maximum*cfg['warmup_ratio']))
    history=[]; steps=0; start=time.monotonic(); limit=max(0.,deadline-start)
    stopped=False
    for epoch in range(1,epochs+1):
        model.train(); order=torch.randperm(len(y),device=device); total=0.; count=0
        for ids in order.split(batch):
            if time.monotonic()>=deadline:
                stopped=True; break
            ratio=(steps+1)/warmup if steps<warmup else 0.01+0.99*(1+math.cos(math.pi*(steps-warmup)/max(1,maximum-warmup)))/2
            for group in optimizer.param_groups: group['lr']=cfg['learning_rate']*ratio
            prediction=model(x[ids]); loss=(prediction-y[ids]).square().mean()
            if not bool(torch.isfinite(loss)): raise ValueError('nonfinite neural objective')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step(); steps+=1; total+=float(loss.detach())*len(ids); count+=len(ids)
        if count:
            entry={'epoch':epoch,'epochs':epochs,'steps':steps,'observations':count,'complete':count==len(y),
                   'train_mse_scaled':total/count,'training_seconds':time.monotonic()-start}
            history.append(entry)
            if epoch%25==0 or stopped or epoch==epochs: print(json.dumps({'phase':'train',**entry}),flush=True)
        if stopped: break
    optimization_seconds=time.monotonic()-start
    if not history or not steps: raise ValueError('no optimizer updates')
    model.eval(); indices=np.arange(min(32,len(y)))
    with torch.no_grad(): probe=model(x[indices]).cpu().tolist()
    final=models.cpu_state(model)
    if not all(bool(torch.isfinite(v).all()) for v in final.values()): raise ValueError('nonfinite final tensors')
    torch.save(initial,out/'initial_weights.pt'); torch.save(final,out/'weights.pt'); torch.save(optimizer.state_dict(),out/'optimizer.pt')
    (out/'history.json').write_text(json.dumps(history,allow_nan=False)+'\n')
    return probe,{'from_scratch':True,'warm_start':False,'parameters':sum(p.numel() for p in model.parameters()),
                  'initial_parameters_sha256':models.state_digest(initial),'final_parameters_sha256':models.state_digest(final),
                  'steps':steps,'maximum_steps':maximum,'epochs_completed':sum(h['complete'] for h in history),
                  'final_epoch':history[-1]['epoch'],'endpoint':'predeclared_wall_time_final_update' if stopped else 'fixed_final_epoch',
                  'optimization_seconds':optimization_seconds,'optimization_time_limit_seconds':limit,'device':device,'output_heads':1}


def train(train_csv,prepared_dir,out_dir,wall_sec,seed,config):
    started=time.monotonic(); prepared=Path(prepared_dir)
    manifest=features.validate_prepared(prepared,train_csv,config); arrays=features.load_state(prepared/'prepared.npz')
    if set(arrays)!={'train_x','train_y','raw_train_y'}: raise ValueError('nonblind training arrays')
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('fresh model directory required')
    deadline=started+wall_sec-config['train']['export_reserve_seconds']; kind=config['model']['kind']
    cfg=config['model']; x=arrays['train_x']; y=arrays['train_y']; indices=np.arange(min(32,len(y)))
    details={'from_scratch':True,'warm_start':False,'selection':'final_artifact','training_observations':len(y),'output_heads':1}
    if kind in NEURAL:
        probe,more=fit_neural(arrays,manifest,out,seed,config,deadline); details.update(more)
    elif kind=='xgb':
        import xgboost as xgb
        model=xgb.XGBRegressor(**{k:v for k,v in cfg.items() if k!='kind'},random_state=seed,n_jobs=config['train']['threads'],tree_method='hist',device='cpu')
        model.fit(x,y); model.save_model(out/'booster.ubj')
        (out/'booster_config.json').write_text(model.get_booster().save_config()+'\n')
        probe=model.predict(x[indices]).tolist(); details.update(trees=len(model.get_booster().get_dump()),endpoint='fixed_final_tree',device='cpu',xgboost=xgb.__version__)
    else:
        import joblib
        if kind=='extra_trees':
            from sklearn.ensemble import ExtraTreesRegressor
            model=ExtraTreesRegressor(**{k:v for k,v in cfg.items() if k!='kind'},random_state=seed,n_jobs=config['train']['threads'],warm_start=False)
            model.fit(x,y)
        elif kind=='extra_boost':
            from models import ExtraGradientBoosting
            model=ExtraGradientBoosting(cfg,seed).fit(x,y,deadline)
            (out/'history.json').write_text(json.dumps(model.history_,allow_nan=False)+'\n')
        else: raise ValueError('unknown learner')
        joblib.dump(model,out/'estimator.joblib')
        probe=model.predict(x[indices]).tolist(); details.update(trees=len(model.estimators_),endpoint='fixed_final_tree',device='cpu')
    for name in ['feature_manifest.json','preprocessor.npz']: shutil.copyfile(prepared/name,out/name)
    (out/'final_probe.json').write_text(json.dumps({'indices':indices.tolist(),'scaled_predictions':probe},allow_nan=False)+'\n')
    meta={'protocol':PROTOCOL,'kind':kind,'seed':seed,'dimension':manifest['dimension'],'blocks':manifest['blocks'],
          'model_config':cfg,'train_config':config['train'],'train_sha256':manifest['train_sha256'],
          'training_observations':len(y),'development_observations':0,'source_features':False,'details':details}
    (out/'model.json').write_text(json.dumps(meta,indent=2,sort_keys=True,allow_nan=False)+'\n')
    if time.monotonic()-started>wall_sec: raise TimeoutError('training/export budget exceeded')


def predict(smiles,ckpt_dir,seed,config):
    root=Path(ckpt_dir); meta=json.loads((root/'model.json').read_text()); manifest=json.loads((root/'feature_manifest.json').read_text())
    # Prediction seeds are independent of the training seed recorded in the model.
    if meta['protocol']!=PROTOCOL or type(meta.get('seed')) is not int or meta['model_config']!=config['model'] or manifest['recipe']!=features.recipe(config):
        raise ValueError('wrong final model identity')
    state=features.load_state(root/'preprocessor.npz')
    x=features.transform_x(features.raw_features(smiles,manifest['recipe'],threads=config['train']['threads']),state,manifest['recipe'])
    kind=meta['kind']
    if kind=='xgb':
        import xgboost as xgb
        model=xgb.XGBRegressor(n_jobs=config['train']['threads'],device='cpu'); model.load_model(root/'booster.ubj'); prediction=model.predict(x)
    elif kind in {'extra_trees','extra_boost'}:
        import joblib
        model=joblib.load(root/'estimator.joblib'); prediction=model.predict(x)
    else:
        import torch
        import models
        torch.set_num_threads(config['train']['threads']); torch.backends.mha.set_fastpath_enabled(False)
        model=models.MolecularRegressor(meta['blocks'],meta['model_config'])
        model.load_state_dict(torch.load(root/'weights.pt',map_location='cpu',weights_only=True)); model.eval()
        parts=[]
        with torch.no_grad():
            for begin in range(0,len(x),config['predict']['batch_size']):
                parts.extend(model(torch.as_tensor(x[begin:begin+config['predict']['batch_size']],dtype=torch.float32)).tolist())
        prediction=np.asarray(parts)
    return features.unscale_y(prediction,state).tolist()
