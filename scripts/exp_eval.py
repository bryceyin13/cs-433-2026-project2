"""Reconstruct and score the 30 VMR inputs from the exp inference experiment."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
import yaml

from data.dataset import CachedShape
from main.inference import load_model, reconstruct
from utils.geometry import surface_distances
from utils.paths import ROOT, VMR_DATA, VMR_MANIFEST, project_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=VMR_DATA)
    parser.add_argument("--output", type=Path, default=Path("runs/exp_eval"))
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / "main/config.yaml").read_text())
    plan = json.loads(VMR_MANIFEST.with_name("exp_cases.json").read_text())
    manifest = json.loads(VMR_MANIFEST.read_text())
    rows = {row["model"]: row for row in manifest["models"]}
    torch.set_num_threads(config["runtime"]["cpu_threads"])
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    model = load_model(args.checkpoint, device)
    output = project_output(args.output)
    output.mkdir(parents=True, exist_ok=True)

    fields = ("model", "subset", "resolution", "status", "cd", "hd", "connected_components")
    with project_output(output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for case in plan["cases"]:
            name, subset = case["model"], case["subset"]
            shape = CachedShape(rows[name], args.data_root, device, manifest["settings"], load_sdf=False)
            with np.load(args.data_root / rows[name]["cache"] / "geometry.npz") as geometry:
                truth = trimesh.Trimesh(geometry["gt_vertices"], geometry["gt_faces"], process=False)
            for mesh, report in reconstruct(
                model, shape, config, plan["resolutions"], output / subset / name, sparse=(subset == "sparse")
            ):
                values = dict(case, resolution=report["resolution"], status=report["status"])
                if mesh is not None:
                    values.update(surface_distances(
                        mesh, truth, plan["metric_samples"], config["inference"]["seed"]
                    ))
                    groups = trimesh.graph.connected_components(
                        mesh.edges_unique, nodes=np.arange(len(mesh.vertices))
                    )
                    values["connected_components"] = len(groups)
                else:
                    values["connected_components"] = 0
                writer.writerow(values)
                stream.flush()
                print(f"{subset}/{name} {report['resolution']}³ {report['status']}", flush=True)


if __name__ == "__main__":
    main()
