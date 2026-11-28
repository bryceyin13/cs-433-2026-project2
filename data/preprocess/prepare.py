"""Build the VMR contour and signed-distance caches from the original meshes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
import vtk

from data.preprocess.contours import pack_contours
from data.preprocess.ct import cut_contours, read_gt
from data.preprocess.warp_sdf import MeshSDF
from utils.paths import TEMP, VMR_DATA, VMR_MANIFEST, project_output


def prepare_case(row, frame, raw_root, output, settings):
    poly, vertices, faces = read_gt(raw_root / frame["gt"])
    loops, planes, origins, normals = cut_contours(poly, vertices, frame)

    mesh = trimesh.Trimesh(vertices, faces, process=True)
    mesh.fix_normals(multibody=True)
    center = np.asarray(row["center"])
    scale = row["world_scale"]
    vertices = (mesh.vertices - center) / scale
    faces = np.asarray(mesh.faces)
    triangles = vertices[faces]
    areas = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    cdf = np.cumsum(areas)
    cdf /= cdf[-1]

    destination = project_output(output / row["cache"])
    destination.mkdir(parents=True, exist_ok=True)
    resolution = settings["resolution"]
    field = MeshSDF(vertices.astype(np.float32), faces.astype(np.int32), TEMP / "warp")
    with TemporaryDirectory(dir=TEMP) as staging:
        staging = Path(staging)
        np.savez_compressed(
            staging / "geometry.npz", gt_vertices=vertices.astype(np.float32),
            gt_faces=faces.astype(np.int32), face_cdf=cdf,
        )
        np.savez_compressed(
            staging / "contours.npz", **pack_contours(loops, planes, origins, normals, center, scale)
        )
        volume = np.lib.format.open_memmap(
            staging / "sdf_512.npy", mode="w+", dtype=np.float32, shape=(resolution,) * 3
        )
        for start in range(0, resolution, 16):
            end = min(start + 16, resolution)
            volume[start:end] = field.slab(resolution, start, end - start)
        volume.flush()
        del volume
        for path in staging.iterdir():
            path.replace(project_output(destination / path.name))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True, help="VMR directory containing the model folders")
    parser.add_argument("--output", type=Path, default=VMR_DATA)
    parser.add_argument("--model", action="append", help="Prepare only the specified model ID")
    args = parser.parse_args()

    vtk.vtkMultiThreader.SetGlobalMaximumNumberOfThreads(1)
    vtk.vtkSMPTools.Initialize(1)
    TEMP.mkdir(exist_ok=True)
    output = project_output(args.output)
    manifest = json.loads(VMR_MANIFEST.read_text())
    frames = json.loads(VMR_MANIFEST.with_name("ct_geometry.json").read_text())
    wanted = set(args.model or frames)
    if unknown := wanted.difference(frames):
        parser.error(f"Unknown VMR model(s): {', '.join(sorted(unknown))}")
    for row in manifest["models"]:
        name = row["model"]
        if name in wanted:
            prepare_case(row, frames[name], args.raw_root, output, manifest["settings"])
            print(f"Prepared {name}", flush=True)


if __name__ == "__main__":
    main()
