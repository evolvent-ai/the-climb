"""Render fixed cameras using the released GeoSVR model and renderer."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.cameras import MiniCam
from src.config import cfg, update_config
from src.sparse_voxel_model import SparseVoxelModel
from src.utils.graphics_utils import getWorld2View2


def main():
    parser = ArgumentParser()
    parser.add_argument('model_path')
    parser.add_argument('--cameras', required=True)
    parser.add_argument('--write-dir', required=True)
    args = parser.parse_args()
    update_config(str(Path(args.model_path) / 'config.yaml'))
    cfg.model.model_path = args.model_path
    model = SparseVoxelModel(cfg.model)
    model.load_iteration(-1)
    model.freeze_vox_geo()
    output = Path(args.write_dir)
    output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for row in json.loads(Path(args.cameras).read_text()):
            w2c = getWorld2View2(np.asarray(row['R']), np.asarray(row['T']))
            camera = MiniCam(np.linalg.inv(w2c), row['fovx'], row['fovy'],
                             row['width'], row['height'])
            color = model.render(camera, track_max_w=False, output_depth=False,
                                 output_normal=False, output_T=False)['color']
            pixels = (color.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
            Image.fromarray(pixels).save(output / f"{row['name']}.png")


if __name__ == '__main__':
    main()
