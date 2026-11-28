"""Reconstruct a VMR surface from its CT contours and a trained checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from data.dataset import CachedShape
from main.model import SurfaceField
from utils.geometry import query_sdf, sdf_to_mesh
from utils.paths import ROOT, VMR_DATA, VMR_MANIFEST, project_output
from utils.randomness import inference_rng, seed_for


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    model = SurfaceField()
    model.load_checkpoint(checkpoint)
    return model.to(device)


def export_reconstruction(field, row, output):
    output = project_output(output)
    output.mkdir(parents=True, exist_ok=True)
    np.save(project_output(output / "sdf_model.npy"), field)
    mesh_model = project_output(output / "mesh_model.ply")
    mesh_world = project_output(output / "mesh_world.ply")
    sdf_range = [float(field.min()), float(field.max())]
    mesh = None
    if sdf_range[0] < 0 < sdf_range[1]:
        mesh = sdf_to_mesh(field)
        mesh.export(mesh_model)
        world_mesh = mesh.copy()
        world_mesh.vertices = mesh.vertices * row["world_scale"] + np.asarray(row["center"])
        world_mesh.export(mesh_world)
    else:
        mesh_model.unlink(missing_ok=True)
        mesh_world.unlink(missing_ok=True)
    report = {
        "status": "ok" if mesh is not None else "no_zero_level",
        "axis_order": "XYZ",
        "resolution": field.shape[0],
        "model_corner": [-1.0] * 3,
        "model_spacing": 2 / (field.shape[0] - 1),
        "sdf_model_range": sdf_range,
        "center": row["center"],
        "world_scale": row["world_scale"],
    }
    project_output(output / "export.json").write_text(json.dumps(report, indent=2) + "\n")
    return mesh, report


def reconstruct(model, shape, config, resolutions, output, *, sparse=False):
    protocol = config["inference"]
    cloud, _, _ = shape.input_for(0, 0, full=True, sparse=sparse)
    seed = seed_for(protocol["seed"], shape.row["model"], "mesh-dropout")
    with inference_rng(model, seed):
        latent = model.encode(cloud[None], config["model"]["test_tokens"])
    for resolution in resolutions:
        field = query_sdf(model, latent, resolution, protocol["query_chunk"], shape.settings["clip_value"])
        mesh, report = export_reconstruction(field, shape.row, output / str(resolution))
        del field
        yield mesh, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", required=True, help="VMR model ID")
    parser.add_argument("--data-root", type=Path, default=VMR_DATA)
    parser.add_argument("--manifest", type=Path, default=VMR_MANIFEST)
    parser.add_argument("--config", type=Path, default=ROOT / "main/config.yaml")
    parser.add_argument("--output", type=Path, default=Path("runs/inference"))
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--sparse", action="store_true", help="Use nonempty planes 5, 15, 25, ...")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    manifest = json.loads(args.manifest.read_text())
    rows = {row["model"]: row for row in manifest["models"]}
    if args.model not in rows:
        parser.error(f"Unknown VMR model: {args.model}")
    resolution = args.resolution if args.resolution is not None else config["inference"]["resolution"]
    if resolution < 2:
        parser.error("Resolution must be at least 2")

    torch.set_num_threads(config["runtime"]["cpu_threads"])
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    shape = CachedShape(rows[args.model], args.data_root, device, manifest["settings"], load_sdf=False)
    variant = "sparse" if args.sparse else "full"
    output = project_output(args.output) / args.model / variant
    for _, report in reconstruct(model, shape, config, [resolution], output, sparse=args.sparse):
        print(f"{output / str(resolution)} ({report['status']})")


if __name__ == "__main__":
    main()
