"""Trusted library-only kernel seed. No candidate source, data or weights."""
import json
import time
from pathlib import Path
import torch
from fla.layers.gla import GatedLinearAttention
from fla.layers.delta_net import DeltaNet
from fla.layers.kda import KimiDeltaAttention
from fla.models.utils import Cache

torch.manual_seed(1701)
torch.set_num_threads(4)
shapes=json.loads(Path('/output/shapes.json').read_text())
# These fixed public layer geometries cover the starter and published references.
# Other candidates may compile additional kernels in their own disposable copy.
layers=(
 ('gla',GatedLinearAttention(hidden_size=576,expand_k=.5,expand_v=1.,num_heads=4,mode='chunk',norm_eps=1e-5,layer_idx=0)),
 ('delta',DeltaNet(hidden_size=576,expand_k=1.,expand_v=1.,num_heads=9,mode='chunk',use_beta=True,use_gate=False,use_short_conv=True,conv_size=4,qk_activation='silu',qk_norm='l2',norm_eps=1e-5,layer_idx=0)),
 ('kda',KimiDeltaAttention(hidden_size=576,expand_v=1,head_dim=160,num_heads=3,mode='chunk',use_short_conv=True,conv_size=4,safe_gate=True,lower_bound=-5.,norm_eps=1e-5,layer_idx=0)))
for name,layer in layers:
 layer.cuda().eval()
 for batch,length in shapes:
  if type(batch) is not int or type(length) is not int or not 1<=batch<=16 or not 1<=length<=2048:raise ValueError('Invalid warmup shape')
  x=torch.randn(batch,length,576,device='cuda')
  started=time.monotonic()
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   layer(x)
   _,_,state=layer(x,past_key_values=Cache(),use_cache=True)
   layer(x,past_key_values=state,use_cache=True)
  torch.cuda.synchronize()
  print('WARM='+json.dumps(dict(layer=name,shape=[batch,length],elapsed_sec=time.monotonic()-started)),flush=True)
 layer.cpu()
cache=Path('/output/.triton')
print('WARM_RESULT='+json.dumps(dict(shapes=shapes,cubins=len(list(cache.rglob('*.cubin'))),autotune_files=len(list(cache.rglob('*.autotune.json'))),bytes=sum(p.stat().st_size for p in cache.rglob('*') if p.is_file()))),flush=True)
