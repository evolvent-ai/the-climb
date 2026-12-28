"""Refine fused mesh vertices from fitted depths and training cameras."""
import numpy as np
import open3d as o3d
import torch
from torch.nn import functional as F
from utils.graphics_utils import get_points_from_depth

def refine_vertices(mesh, views, depths, voxel, steps):
    """Fit fused vertices to robust multiview tangent planes of rendered depths.

    Correspondences use only training cameras and the fitted field. Visibility,
    depth proximity and normal agreement reject occlusions and discontinuities;
    a damped 3D solve bounds each update to one TSDF voxel.
    """
    planes = []
    for view, depth in zip(views, depths):
        height, width = depth.shape
        depth = torch.from_numpy(depth).cuda()
        points = get_points_from_depth(view, depth).reshape(height, width, 3)
        dx = points[1:-1, 2:] - points[1:-1, :-2]
        dy = points[2:, 1:-1] - points[:-2, 1:-1]
        normal = torch.zeros_like(points)
        valid = (depth[1:-1, 2:] > 0) & (depth[1:-1, :-2] > 0)
        valid &= (depth[2:, 1:-1] > 0) & (depth[:-2, 1:-1] > 0)
        normal[1:-1, 1:-1] = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1) * valid[..., None]
        planes.append(torch.cat((depth[None], normal.permute(2, 0, 1)), dim=0)[None])
    vertices = torch.as_tensor(np.asarray(mesh.vertices), dtype=torch.float32, device='cuda').clone()
    mesh.compute_vertex_normals()
    normals = torch.as_tensor(np.asarray(mesh.vertex_normals), dtype=torch.float32, device='cuda')
    identity = torch.eye(3, device='cuda')[None]
    for _ in range(steps):
        for start in range(0, len(vertices), 131072):
            xyz = vertices[start:start + 131072]
            surface_normal = normals[start:start + len(xyz)]
            matrix = torch.zeros((len(xyz), 3, 3), device='cuda')
            rhs = torch.zeros_like(xyz)
            count = torch.zeros(len(xyz), device='cuda')
            for view, maps in zip(views, planes):
                rotation = view.world_view_transform[:3, :3]
                translation = view.world_view_transform[3, :3]
                camera = xyz @ rotation + translation
                z = camera[:, 2].clamp_min(1e-8)
                height, width = maps.shape[-2:]
                u = camera[:, 0] / z * view.Fx + view.Cx
                v = camera[:, 1] / z * view.Fy + view.Cy
                grid = torch.stack((2 * u / (width - 1) - 1,
                                    2 * v / (height - 1) - 1), dim=-1)
                sampled = F.grid_sample(maps, grid[None, None], align_corners=True)[0, :, 0].T
                observed_depth = sampled[:, 0]
                normal = F.normalize(sampled[:, 1:], dim=-1)
                q_camera = camera / z[:, None] * observed_depth[:, None]
                q = (q_camera - translation) @ rotation.T
                ray = F.normalize(xyz - view.camera_center, dim=-1)
                incidence = (normal * ray).sum(-1).abs()
                signed_distance = (normal * (q - xyz)).sum(-1)
                valid = (grid.abs() < 1).all(-1) & (camera[:, 2] > 0) & (observed_depth > 0)
                valid &= (observed_depth - z).abs() < 8 * voxel
                valid &= (normal * surface_normal).sum(-1).abs() > 0.7
                valid &= incidence > 0.2
                weight = valid.float() * incidence.square() / (1 + (signed_distance / (2 * voxel)).square())
                matrix += weight[:, None, None] * normal[:, :, None] * normal[:, None, :]
                rhs += weight[:, None] * normal * signed_distance[:, None]
                count += valid.float()
            damping = (matrix.diagonal(dim1=1, dim2=2).sum(-1) * 0.05).clamp_min(1e-6)
            update = torch.linalg.solve(matrix + damping[:, None, None] * identity, rhs)
            update *= (voxel / torch.linalg.vector_norm(update, dim=-1).clamp_min(voxel))[:, None]
            vertices[start:start + len(xyz)] += update * (count >= 2)[:, None]
    mesh.vertices = o3d.utility.Vector3dVector(vertices.cpu().numpy().astype(np.float64))
    mesh.compute_vertex_normals()
    return mesh
