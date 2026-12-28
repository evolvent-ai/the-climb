"""Complementary narrow/wide TSDF surfaces with projective refinement.

The narrow surface carries fine detail. Wide-band triangles fill regions farther
than the declared margin from it. All choices use one global development recipe.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from scipy.spatial import cKDTree

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from mesh_extract import post_process_mesh
from mesh_refine import refine_vertices
from scene import GaussianModel, Scene
from utils.general_utils import safe_state


def fuse(views, depths, colors, voxel, truncation_ratio, components):
    grid = o3d.t.geometry.VoxelBlockGrid(
        attr_names=('tsdf', 'weight', 'color'),
        attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
        attr_channels=(1, 1, 3), voxel_size=voxel, block_resolution=16,
        block_count=50000, device=o3d.core.Device('CPU:0'))
    for view, depth, color in zip(views, depths, colors):
        depth_image = o3d.t.geometry.Image(np.ascontiguousarray(depth))
        color_image = o3d.t.geometry.Image(np.ascontiguousarray(color))
        intrinsic = o3d.core.Tensor(np.array([[view.Fx, 0, view.Cx],
            [0, view.Fy, view.Cy], [0, 0, 1]], dtype=np.float64))
        extrinsic = o3d.core.Tensor(view.world_view_transform.T.cpu().numpy().astype(np.float64))
        blocks = grid.compute_unique_block_coordinates(depth_image, intrinsic, extrinsic,
                                                       1.0, 8.0, truncation_ratio)
        grid.integrate(blocks, depth_image, color_image, intrinsic, extrinsic,
                       1.0, 8.0, truncation_ratio)
    mesh = grid.extract_triangle_mesh().to_legacy()
    mesh.compute_vertex_normals()
    return post_process_mesh(mesh, components)


def fill_holes(narrow, wide, margin):
    narrow_vertices, wide_vertices = np.asarray(narrow.vertices), np.asarray(wide.vertices)
    if not len(narrow_vertices):
        return wide
    if not len(wide_vertices):
        return narrow
    distance, _ = cKDTree(narrow_vertices).query(wide_vertices, workers=8)
    keep = (distance > margin)[np.asarray(wide.triangles)].all(axis=1)
    wide.remove_triangles_by_mask(~keep)
    wide.remove_unreferenced_vertices()
    return narrow + wide


def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument('--voxel-size', type=float, default=0.00075)
    parser.add_argument('--wide-band', type=float, default=8.0)
    parser.add_argument('--narrow-band', type=float, default=2.0)
    parser.add_argument('--num-cluster', type=int, default=1)
    parser.add_argument('--refine-steps', type=int, default=0)
    args = get_combined_args(parser)
    safe_state(False)
    dataset, pipe = model.extract(args), pipeline.extract(args)
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, dataset.sg_degree)
        scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
        views = scene.getTrainCameras()
        background = torch.ones(3, dtype=torch.float32, device='cuda')
        depths, colors = [], []
        for view in views:
            maps = render(view, gaussians, pipe, background, dataset.kernel_size)
            depth = maps['median_depth'].clone()
            if view.gt_mask is not None:
                depth[view.gt_mask < 0.5] = 0
            depths.append(depth[0].cpu().numpy())
            colors.append(maps['render'].clamp(0, 1).permute(1, 2, 0).cpu().numpy())
        wide = fuse(views, depths, colors, args.voxel_size, args.wide_band, args.num_cluster)
        if args.narrow_band > 0:
            narrow = fuse(views, depths, colors, args.voxel_size, args.narrow_band, args.num_cluster)
            wide = fill_holes(narrow, wide, args.voxel_size * args.wide_band)
        if args.refine_steps:
            wide = refine_vertices(wide, views, depths, args.voxel_size, args.refine_steps)
        o3d.io.write_triangle_mesh(str(Path(dataset.model_path) / 'recon_post.ply'), wide)


if __name__ == "__main__":
    main()
