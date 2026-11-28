"""VMR intersections of an original GT mesh with the original CT planes."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy


def read_gt(path):
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(Path(path).resolve()))
    reader.Update()
    poly = reader.GetOutput()
    vertices = vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)
    faces = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3).copy()
    ids = numpy_to_vtk(np.arange(len(faces), dtype=np.int64), deep=True)
    ids.SetName("face_id")
    poly.GetCellData().AddArray(ids)
    return poly, vertices, faces


def plane_cutter(poly):
    cutter = vtk.vtkPlaneCutter()
    cutter.SetInputData(poly)
    cutter.SetPlane(vtk.vtkPlane())
    cutter.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
    return cutter


def cut_segments(cutter, origin, normal):
    cutter.GetPlane().SetOrigin(origin)
    cutter.GetPlane().SetNormal(normal)
    cutter.Update()
    cut = cutter.GetOutput()
    if not cut.GetNumberOfLines():
        return np.empty((0, 2, 3)), np.empty(0, dtype=np.int64)
    lines = cut.GetLines()
    vertices = vtk_to_numpy(cut.GetPoints().GetData())
    segments = vertices[vtk_to_numpy(lines.GetConnectivityArray()).reshape(-1, 2)]
    face_ids = vtk_to_numpy(cut.GetCellData().GetArray("face_id")).copy()
    valid = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) > 1e-10
    return segments[valid], face_ids[valid]


def intersection_loops(segments, face_ids, tolerance):
    """Weld section endpoints and traverse closed components in source order."""
    if not len(segments):
        return []
    vertices, inverse = np.unique(segments.reshape(-1, 3), axis=0, return_inverse=True)
    pairs = cKDTree(vertices).query_pairs(tolerance, output_type="ndarray")
    if len(pairs):
        graph = coo_matrix((np.ones(2 * len(pairs)), (pairs.T.ravel(), pairs[:, ::-1].T.ravel())), shape=(len(vertices), len(vertices)))
        _, labels = connected_components(graph, directed=False)
        _, representative = np.unique(labels, return_index=True)
        vertices = vertices[representative]
        inverse = labels[inverse]
    edges = inverse.reshape(-1, 2)
    valid = edges[:, 0] != edges[:, 1]
    edges, face_ids = edges[valid], face_ids[valid]
    if not len(edges):
        return []
    graph = coo_matrix((np.ones(2 * len(edges)), (edges.T.ravel(), edges[:, ::-1].T.ravel())), shape=(len(vertices), len(vertices)))
    _, labels = connected_components(graph, directed=False)
    degree = np.bincount(edges.ravel(), minlength=len(vertices))
    edge_labels = labels[edges[:, 0]]
    order = np.argsort(edge_labels, kind="stable")
    split = np.flatnonzero(np.diff(edge_labels[order])) + 1
    loops = []
    for indices in np.split(order, split):
        ids = np.unique(edges[indices])
        if np.any(degree[ids] != 2):
            continue
        adjacency = defaultdict(list)
        for edge_index in indices:
            a, b = edges[edge_index]
            adjacency[a].append((b, edge_index))
            adjacency[b].append((a, edge_index))
        start = int(ids.min())
        current, previous, ordered_vertices, ordered_edges = start, -1, [], []
        while True:
            ordered_vertices.append(current)
            choices = adjacency[current]
            following, edge_index = next((v, e) for v, e in choices if e != previous)
            ordered_edges.append(edge_index)
            current, previous = following, edge_index
            if current == start:
                break
        if len(ordered_edges) == len(indices) and len(ordered_vertices) >= 3:
            loops.append((vertices[ordered_vertices], face_ids[ordered_edges]))
    return loops


def cut_contours(poly, vertices, frame):
    """Return intersected closed rings and their original plane ordering."""
    header = frame["image_header"]
    transform = frame["image_to_gt"]
    rotation = np.asarray(transform["rotation"])
    scale = transform["scale"]
    matrix = scale * rotation @ np.asarray(header["matrix"])
    origin = scale * rotation @ np.asarray(header["origin"]) + transform["translation"]
    normal = np.cross(matrix[:, 0], matrix[:, 1])
    normal /= np.linalg.norm(normal)
    extent = header["extent"]
    indices = np.arange(extent[4], extent[5] + 1, dtype=np.int64)
    origins = origin + indices[:, None] * matrix[:, 2]
    normals = np.tile(normal, (len(indices), 1))
    weld = np.linalg.norm(np.ptp(vertices, axis=0)) * 1e-11
    cutter = plane_cutter(poly)
    loops, plane_ids = [], []
    for plane_id, plane_origin in enumerate(origins):
        segments, face_ids = cut_segments(cutter, plane_origin, normal)
        for ring, _ in intersection_loops(segments, face_ids, weld):
            loops.append(ring)
            plane_ids.append(plane_id)
    return loops, np.asarray(plane_ids, dtype=np.int64), origins, normals
