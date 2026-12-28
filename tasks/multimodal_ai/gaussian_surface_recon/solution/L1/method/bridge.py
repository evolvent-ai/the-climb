"""Fixed-interface development adapter for the full released GeoSVR DTU recipe."""
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

VENDOR = Path(__file__).resolve().parent/'vendor'


def run(script, args, out_dir):
    env = dict(os.environ, OMP_NUM_THREADS='8', PYTHONPATH=str(VENDOR))
    subprocess.run([sys.executable, str(VENDOR/script), *map(str,args)],cwd=out_dir,env=env,check=True)


def fit(scene_dir, out_dir, profile, config_path='config.yaml'):
    cfg=yaml.safe_load(Path(config_path).read_text())
    cfg['profile']=profile
    Path(out_dir).mkdir(parents=True,exist_ok=True)
    (Path(out_dir)/'bridge_config.json').write_text(json.dumps(cfg))
    recipe = 'dtu_mesh.yaml' if profile == 'object' else 'mipnerf360_mesh.yaml'
    run('train.py',['--cfg_files',VENDOR/'cfg'/recipe,'--source_path',scene_dir,
        '--model_path',out_dir,'--seed',cfg['seed'],*cfg[profile]['train_args']],out_dir)


def extract(out_dir):
    cfg=json.loads((Path(out_dir)/'bridge_config.json').read_text())
    run('render.py',[out_dir,'--skip_test','--use_jpg'],out_dir)
    run('mesh_extract/tsdf_mesh.py',[out_dir,*cfg['object']['extract_args']],out_dir)
    return str(Path(out_dir)/'mesh/tsdf/tsdf_fusion_post.ply')


def render(out_dir, cameras, write_dir):
    camera_path=Path(out_dir)/'render_cameras.json'
    camera_path.write_text(json.dumps(cameras))
    run('render_contract.py',[out_dir,'--cameras',camera_path,'--write-dir',write_dir],out_dir)
