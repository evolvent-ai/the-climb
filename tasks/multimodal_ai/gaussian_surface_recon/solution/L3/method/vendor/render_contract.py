"""Render the task's camera list with the released GSS color renderer."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel, render
from scene.cameras import MiniCam
from utils.general_utils import safe_state
from utils.graphics_utils import getProjectionMatrix, getWorld2View2
from utils.system_utils import searchForMaxIteration


def camera_from_json(cam):
    world_view = torch.tensor(getWorld2View2(np.asarray(cam['R']), np.asarray(cam['T']))).T.cuda()
    projection = getProjectionMatrix(znear=0.01, zfar=100.0,
        fovX=cam['fovx'], fovY=cam['fovy']).T.cuda()
    return MiniCam(cam['width'], cam['height'], cam['fovy'], cam['fovx'],
                   0.01, 100.0, world_view, world_view @ projection)


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument('--cameras', required=True)
    parser.add_argument('--write-dir', required=True)
    args = get_combined_args(parser)
    safe_state(False)
    dataset, pipe = model.extract(args), pipeline.extract(args)
    gaussians = GaussianModel(dataset.sh_degree, dataset.sg_degree)
    iteration = searchForMaxIteration(str(Path(dataset.model_path) / 'point_cloud'))
    gaussians.load_ply(str(Path(dataset.model_path) / 'point_cloud' / f'iteration_{iteration}' / 'point_cloud.ply'))
    background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0],
                              dtype=torch.float32, device='cuda')
    output = Path(args.write_dir)
    output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for camera in json.loads(Path(args.cameras).read_text()):
            color = render(camera_from_json(camera), gaussians, pipe, background,
                           dataset.kernel_size, require_depth=False)['render']
            pixels = (color.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
            Image.fromarray(pixels).save(output / f"{camera['name']}.png")


if __name__ == '__main__':
    main()
