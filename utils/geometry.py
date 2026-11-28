"""SDF grids, triangle meshes and surface distance metrics."""

import mcubes
import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh


@torch.no_grad()
def query_sdf(model, latent, resolution, chunk, clip_value):
    field = np.empty(resolution ** 3, dtype=np.float32)
    for start in range(0, len(field), chunk):
        end = min(start + chunk, len(field))
        index = torch.arange(start, end, device=latent.device)
        # XYZ output, with Z varying fastest. The GT cache is stored in ZYX.
        points = torch.stack((
            index // resolution**2, (index // resolution) % resolution, index % resolution,
        ), dim=-1).float()
        points = (points / (resolution - 1) * 2 - 1)[None]
        field[start:end] = model.query(points, latent)[0].float().cpu().numpy() * clip_value
    return field.reshape((resolution,) * 3)


def sdf_to_mesh(field):
    vertices, faces = mcubes.marching_cubes(field, 0.0)
    vertices = vertices / (field.shape[0] - 1) * 2 - 1
    mesh = trimesh.Trimesh(vertices, faces[:, [2, 1, 0]], process=False)
    mesh.fix_normals(multibody=True)
    return mesh


def surface_distances(predicted, truth, count, seed):
    p, _ = trimesh.sample.sample_surface(predicted, count, seed=seed)
    y, _ = trimesh.sample.sample_surface(truth, count, seed=seed)
    forward = cKDTree(y).query(p, workers=1)[0]
    backward = cKDTree(p).query(y, workers=1)[0]
    return {
        "cd": float((forward.mean() + backward.mean()) / 2),
        "hd": float(max(forward.max(), backward.max())),
    }
