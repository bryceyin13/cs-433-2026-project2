"""VMR contour, pose and SDF query sampling."""

import itertools
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

from utils.randomness import seed_for


def epoch_pose(row, epoch, settings):
    seed = seed_for(settings['pose_seed'], row['model'], int(epoch), 'pose')
    rng = np.random.Generator(np.random.PCG64(seed))
    rotation = Rotation.random(random_state=rng).as_matrix()
    corners = np.asarray(list(itertools.product(*zip(*row['base_bounds']))), dtype=np.float64)
    scale = min(1., settings['margin'] / np.abs(corners @ rotation.T).max())
    return rotation, float(scale)


def plane_selection(row, plane_ids, epoch, draw, settings):
    seed = seed_for(settings['plane_seed'], row['model'], int(epoch), int(draw), 'planes')
    rng = np.random.Generator(np.random.PCG64(seed))
    count = round(len(plane_ids) * settings['plane_fraction'])
    return np.sort(rng.choice(plane_ids, count, replace=False))


def partition_rows(rows, rank, world_size):
    return sorted(rows, key=lambda row: row['model'])[rank::world_size]


def epoch_batch(rows, epoch, batch_index, batch_size, steps_per_epoch, rank, settings):
    order = np.random.Generator(np.random.PCG64(seed_for(settings['shuffle_seed'], rank, epoch, 'order'))).permutation(len(rows))
    padded = np.resize(order, steps_per_epoch * batch_size)
    start = batch_index * batch_size
    return [(rows[int(i)], start + j) for j, i in enumerate(padded[start:start + batch_size])]


class CachedShape:
    def __init__(self, row, data_root, device, settings, load_sdf=True):
        self.row, self.settings = row, settings
        self.device = torch.device(device)
        directory = Path(data_root) / row['cache']
        with np.load(directory / 'contours.npz', allow_pickle=False) as archive:
            for name in archive.files:
                setattr(self, name, torch.from_numpy(archive[name]).to(self.device))
        self.valid_planes = np.unique(self.loop_planes[self.loop_lengths > 0].cpu().numpy())

        if load_sdf:
            with np.load(directory / 'geometry.npz', allow_pickle=False) as geometry:
                for name in ('gt_vertices', 'gt_faces', 'face_cdf'):
                    setattr(self, name, torch.from_numpy(geometry[name]).to(self.device))
            mapped = np.load(directory / 'sdf_512.npy', mmap_mode='r')
            self.volume = torch.from_numpy(np.array(mapped)).to(self.device)[None, None]
            self.inside_cells = self.negative_cells(self.volume[0, 0])

    @staticmethod
    def negative_cells(volume):
        # A negative corner covers every cell that can contain a negative
        # trilinear sample. Rejection within those cells samples continuously.
        n = volume.shape[0] - 1
        cells = volume[:-1, :-1, :-1] < 0
        for z, y, x in itertools.product(range(2), repeat=3):
            if z or y or x:
                cells |= volume[z:z+n, y:y+n, x:x+n] < 0
        return torch.nonzero(cells.reshape(-1), as_tuple=True)[0].to(torch.int32)

    def generator(self, seed):
        return torch.Generator(device=self.device).manual_seed(int(seed))

    @torch.no_grad()
    def distances(self, points, rotation, scale):
        canonical = points @ rotation / scale
        inside = canonical.abs().amax(dim=-1) <= 1
        # Outside the canonical cube the GT is at least this far away. This is
        # a positive lower bound, sufficient for TSDF, near-band and sign labels;
        # it is not reported as an exact untruncated distance outside the cache.
        distance = (canonical.abs() - self.settings['margin']).clamp_min(0).norm(dim=-1) * scale
        if inside.any():
            grid = canonical[inside].reshape(1, 1, 1, -1, 3)
            value = F.grid_sample(self.volume, grid, mode='bilinear', align_corners=True).reshape(-1)
            distance[inside] = value * scale
        return distance

    @torch.no_grad()
    def input_points(self, count, chosen_planes, generator, rotation, scale):
        chosen = torch.as_tensor(chosen_planes, device=self.device)
        include = torch.isin(self.loop_planes, chosen)
        quota = self.loop_lengths * include
        quota = quota / quota.sum() * count
        allocation = quota.floor().long()
        remaining = count - int(allocation.sum())
        allocation[torch.argsort(quota - allocation, descending=True, stable=True)[:remaining]] += 1
        loops = torch.repeat_interleave(torch.arange(len(allocation), device=self.device), allocation, output_size=count)
        offset = allocation.cumsum(0) - allocation
        index = torch.arange(count, device=self.device) - offset[loops]
        phase = torch.rand(len(allocation), device=self.device, generator=generator, dtype=torch.float64)
        position = self.loop_arc_start[loops] + (index + phase[loops]) / allocation[loops] * self.loop_lengths[loops]
        edge = torch.searchsorted(self.edge_arc_end, position.contiguous(), right=True).clamp_max(len(self.starts)-1)
        fraction = ((position - self.edge_arc_start[edge]) / self.edge_lengths[edge]).float()[:, None]
        point = self.starts[edge] + fraction * (self.ends[edge] - self.starts[edge])
        cloud = torch.cat(((point @ rotation.T.to(point.dtype) * scale).float(), self.normals[edge] @ rotation.T), dim=-1)
        return cloud

    @torch.no_grad()
    def surface_anchors(self, count, generator):
        face = torch.searchsorted(self.face_cdf, torch.rand(count, device=self.device, generator=generator, dtype=torch.float64), right=True)
        tri = self.gt_vertices[self.gt_faces[face].long()]
        uv = torch.rand((count, 2), device=self.device, generator=generator)
        uv = torch.where(uv.sum(-1, keepdim=True)>1, 1-uv, uv)
        return tri[:, 0] + uv[:, :1]*(tri[:, 1]-tri[:, 0]) + uv[:, 1:]*(tri[:, 2]-tri[:, 0])

    @torch.no_grad()
    def spatial_queries(self, count, generator, rotation, scale):
        half = count // 2
        result = []
        n = self.settings['resolution'] - 1
        for side in (0, 1):
            pieces, accepted = [], 0
            while accepted < half:
                size = max(1024, 2 * (half-accepted))
                if side == 0:
                    cell = self.inside_cells[torch.randint(len(self.inside_cells), (size,), device=self.device, generator=generator)].long()
                    ijk = torch.stack((cell % n, (cell//n) % n, cell//(n*n)), dim=-1)
                    canonical = (ijk + torch.rand((size, 3), device=self.device, generator=generator)) * (2/n) - 1
                    points = canonical @ rotation.T * scale
                else:
                    points = torch.rand((size, 3), device=self.device, generator=generator) * 2 - 1
                distance = self.distances(points, rotation, scale)
                valid = (distance < 0) if side == 0 else (distance > 0)
                take = min(half-accepted, int(valid.sum()))
                if take:
                    pieces.append(points[valid][:take])
                    accepted += take
            result.append(torch.cat(pieces))
        return torch.cat(result)

    @torch.no_grad()
    def input_for(self, epoch, draw, full=False, sparse=False):
        settings = self.settings
        if full:
            rotation, scale = np.eye(3), 1.
            epoch, draw = 0, 0
            chosen = self.valid_planes[4::10] if sparse else self.valid_planes
        else:
            rotation, scale = epoch_pose(self.row, epoch, settings)
            chosen = plane_selection(self.row, self.valid_planes, epoch, draw, settings)
        rotation = torch.tensor(rotation, dtype=torch.float32, device=self.device)
        phase = 'eval' if full else 'train'
        point_seed = seed_for(settings['point_seed'], self.row['model'], epoch, draw, phase)
        cloud = self.input_points(settings['input_points'], chosen, self.generator(point_seed), rotation, scale)
        return cloud, rotation, scale

    @torch.no_grad()
    def sample(self, epoch, draw, full=False):
        settings = self.settings
        cloud, rotation, scale = self.input_for(epoch, draw, full)
        if full:
            epoch, draw = 0, 0
        phase = 'eval' if full else 'train'
        query_seed = seed_for(settings['query_seed'], self.row['model'], epoch, draw, phase)
        rng = self.generator(query_seed)
        count = settings['queries']
        spatial_count = count // 2
        spatial = self.spatial_queries(spatial_count, rng, rotation, scale)
        anchors = self.surface_anchors(count-spatial_count, rng) @ rotation.T * scale
        sigma = torch.full((len(anchors), 1), settings['sigma'], device=self.device)
        large = round(len(anchors)*settings['sigma_large_fraction'])
        if large:
            sigma[-large:] = settings['sigma_large']
        near = (anchors + torch.randn(anchors.shape, device=self.device, generator=rng)*sigma).clamp(-1, 1)
        query = torch.cat((spatial, near))
        distance = self.distances(query, rotation, scale)
        target = distance.clamp(-settings['clip_value'], settings['clip_value']) / settings['clip_value']
        return cloud, query, target, distance
