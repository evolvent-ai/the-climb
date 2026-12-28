"""Fixed-interface adapter around the released GSS training/extraction CLIs."""
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

VENDOR = Path(__file__).resolve().parent / "vendor"


def run(script, args, out_dir, seed):
    env = dict(os.environ, GSS_SEED=str(seed), OMP_NUM_THREADS="8")
    subprocess.run([sys.executable, str(VENDOR / script), *map(str, args)],
                   cwd=out_dir, env=env, check=True)


def fit(scene_dir, out_dir, profile, config_path="config.yaml"):
    cfg = yaml.safe_load(Path(config_path).read_text())
    cfg["profile"] = profile
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "bridge_config.json").write_text(json.dumps(cfg))
    run("train.py", ["-s", scene_dir, "-m", out_dir, *cfg[profile]["train_args"]],
        out_dir, cfg["seed"])


def extract(out_dir):
    cfg = json.loads((Path(out_dir) / "bridge_config.json").read_text())
    run("hybrid_extract.py", ["-m", out_dir, *cfg["object"]["extract_args"]],
        out_dir, cfg["seed"])
    return str(Path(out_dir) / "recon_post.ply")


def render(out_dir, cameras, write_dir):
    cfg = json.loads((Path(out_dir) / "bridge_config.json").read_text())
    camera_path = Path(out_dir) / "render_cameras.json"
    camera_path.write_text(json.dumps(cameras))
    run("render_contract.py", ["-m", out_dir, "--cameras", camera_path,
        "--write-dir", write_dir], out_dir, cfg["seed"])
