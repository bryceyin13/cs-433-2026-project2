"""Compact contour segments and outward planar normals for VMR sampling."""

from collections import defaultdict

import numpy as np

from utils.polygons import plane_basis, point_in_polygon


def segments(loops, plane_ids, origins, normals):
    groups = defaultdict(list)
    areas = np.zeros(len(loops), dtype=np.longdouble)
    perimeters = np.zeros(len(loops))
    for i, points in enumerate(loops):
        plane = plane_ids[i]
        n = normals[plane]
        # Local centering avoids cancellation when a tiny ring is far from the
        # plane origin. Long double preserves its orientation without a size cutoff.
        local = points.astype(np.longdouble) - points[0].astype(np.longdouble)
        areas[i] = np.cross(local, np.roll(local, -1, axis=0)).sum(0) @ n.astype(np.longdouble) / 2
        perimeters[i] = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum()
        if perimeters[i] > 0:
            groups[int(plane)].append(i)
    depth = np.zeros(len(loops), dtype=int)
    for plane, indices in groups.items():
        u, v = plane_basis(normals[plane])
        polygons = {}
        for i in indices:
            local = loops[i] - origins[plane]
            polygons[i] = np.column_stack((local @ u, local @ v))
        for i in indices:
            depth[i] = sum(
                abs(areas[j]) > abs(areas[i]) and point_in_polygon(polygons[i][0], polygons[j])
                for j in indices if j != i
            )
    starts, ends, outward, ids = [], [], [], []
    for i, points in enumerate(loops):
        next_points = np.roll(points, -1, axis=0)
        tangent = next_points-points
        length = np.linalg.norm(tangent, axis=1)
        good = length > 0
        if not good.any():
            continue
        tangent = tangent[good]/length[good, None]
        n = np.cross(tangent, normals[plane_ids[i]])
        n *= float(np.sign(areas[i]))*(-1 if depth[i] % 2 else 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        starts.append(points[good])
        ends.append(next_points[good])
        outward.append(n)
        ids.append(np.full(int(good.sum()), i, dtype=np.int64))
    return tuple(np.concatenate(parts) for parts in (starts, ends, outward, ids))


def pack_contours(loops, plane_ids, origins, normals, center, scale):
    loops = [(points - center) / scale for points in loops]
    origins = (origins - center) / scale
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    start, end, normal, loop_ids = segments(loops, plane_ids, origins, normals)
    lengths = np.linalg.norm(end-start, axis=1)
    arc_end = np.cumsum(lengths)
    arc_start = np.r_[0., arc_end[:-1]]
    loop_length = np.bincount(loop_ids, weights=lengths, minlength=len(loops))
    first = np.searchsorted(loop_ids, np.arange(len(loops)))
    loop_start = np.zeros(len(loops))
    valid = loop_length > 0
    loop_start[valid] = arc_start[first[valid]]
    return dict(
        starts=start, ends=end, normals=normal.astype('f4'), loop_planes=plane_ids,
        loop_lengths=loop_length, edge_arc_start=arc_start, edge_arc_end=arc_end,
        edge_lengths=lengths, loop_arc_start=loop_start, plane_origins=origins.astype('f4'),
        plane_normals=normals.astype('f4'),
    )
