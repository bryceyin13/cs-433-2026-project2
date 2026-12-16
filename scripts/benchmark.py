#!/usr/bin/env python3
"""Run the four VMR baselines and score their meshes against Project 2 geometry."""

import argparse
import csv
import hashlib
from itertools import permutations, product
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter


CASES = (
    "0041_H_ABAO_AAA", "0066_H_CORO_H", "0078_H_PULM_H", "0136_H_CORO_KD",
    "0137_H_CORO_KD", "0167_H_PULMFON_SVD", "0176_H_CORO_KD", "0191_H_ABAO_AAA",
    "0192_H_ABAO_AAA", "0240_H_AO_COA",
)
GROUPS = {
    "trellis-single": "trellis",
    "trellis-multi": "trellis",
    "trellis2": "trellis2",
    "sam3d": "sam3d",
}
CHECKPOINTS = {
    "trellis": "models/trellis",
    "trellis2": "models/trellis2",
    "sam3d": "models/sam-3d-objects/checkpoints/pipeline.yaml",
}
METRIC_FIELDS = ("model", "subset", "resolution", "status", "cd", "hd", "connected_components")
ALIGNMENT = "gt_similarity_icp"
ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_VIEWS = ROOT / "data/vmr/benchmark_views"
BENCHMARK_PLAN = ROOT / "data/vmr/benchmark_inputs.json"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, contents, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        json.dump(contents, stream, indent=2)
        stream.write("\n")
    try:
        if immutable:
            try:
                os.link(temp, path)
            except FileExistsError:
                if read_json(path) != contents:
                    raise ValueError(f"{path} already records different settings. Use a new --output-root.")
        else:
            temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def input_plan(data_root, seed, multi_views):
    rng = random.Random(seed)
    plan = {"selection_seed": seed, "multi_views": multi_views, "cases": {}}
    for case in CASES:
        cameras = read_json(data_root / case / "cameras.json")
        if cameras["model"] != case:
            raise ValueError(f"Camera metadata does not match {case}")
        views = sorted(cameras["views"], key=lambda view: view["view_id"])
        if len(views) != 20 or len({view["view_id"] for view in views}) != 20:
            raise ValueError(f"{case} must have 20 distinct view IDs")
        first = rng.choice(views)
        selected = [first]
        remaining = [view for view in views if view != first]
        while len(selected) < multi_views:
            # Minimize the largest cosine to any already selected view.
            view = min(remaining, key=lambda candidate: max(
                sum(a * b for a, b in zip(candidate["direction"], chosen["direction"]))
                for chosen in selected
            ))
            selected.append(view)
            remaining.remove(view)

        records = []
        for view in selected:
            image = data_root / case / view["filename"]
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest != view["png_sha256"]:
                raise ValueError(f"PNG hash differs from camera metadata for {image}")
            records.append({"view_id": view["view_id"], "file": f"{case}/{image.name}", "sha256": digest})
        plan["cases"][case] = {
            "single": records[0],
            "multi": records,
            "gt_sha256": cameras["gt_sha256"],
            "center_world": cameras["center_world"],
        }
    return plan


def verify_input_plan(plan, data_root):
    cases = plan["cases"]
    if set(cases) != set(CASES):
        raise ValueError("The input plan must cover the ten benchmark cases.")
    for case, views in cases.items():
        multi = views["multi"]
        if (
            len(multi) != plan["multi_views"]
            or not multi
            or len({view["view_id"] for view in multi}) != len(multi)
            or multi[0] != views["single"]
        ):
            raise ValueError(f"Invalid view selection for {case}")
        for view in multi:
            relative = Path(view["file"])
            if relative.parent != Path(case):
                raise ValueError(f"Expected a PNG path under {case}: {relative}")
            image = data_root / relative
            if hashlib.sha256(image.read_bytes()).hexdigest() != view["sha256"]:
                raise ValueError(f"PNG hash differs from the input plan for {image}")


def read_input(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    rgb = np.asarray(image)
    mask = np.any(rgb != (245, 248, 251), axis=-1)
    if not mask.any() or mask.all():
        raise ValueError(f"Expected both foreground and #F5F8FB background in {path}")
    image.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    return image, rgb, mask


def load_pipeline(model, checkpoint):
    if model == "sam3d":
        try:
            from sam3d_notebook_inference import Inference
        except ModuleNotFoundError as error:
            if error.name != "sam3d_notebook_inference":
                raise
            from inference import Inference

        return Inference(str(checkpoint), compile=False)
    if model == "trellis":
        from trellis.pipelines import TrellisImageTo3DPipeline

        pipeline = TrellisImageTo3DPipeline.from_pretrained(str(checkpoint))
    else:
        from trellis2.pipelines import Trellis2ImageTo3DPipeline

        pipeline = Trellis2ImageTo3DPipeline.from_pretrained(str(checkpoint))
    pipeline.cuda()
    return pipeline


def generate_glb(pipeline, group, paths, args):
    inputs = [read_input(path) for path in paths]
    image, rgb, mask = inputs[0]
    if group == "sam3d":
        return pipeline(rgb, mask, seed=args.seed).get("glb")
    if group.startswith("trellis-"):
        from trellis.utils.postprocessing_utils import to_glb

        if group == "trellis-multi":
            outputs = pipeline.run_multi_image(
                [item[0] for item in inputs], seed=args.seed,
                formats=["gaussian", "mesh"], mode=args.multi_mode,
            )
        else:
            outputs = pipeline.run(image, seed=args.seed, formats=["gaussian", "mesh"])
        return to_glb(outputs["gaussian"][0], outputs["mesh"][0], simplify=0.95, texture_size=1024)

    import o_voxel

    mesh = pipeline.run(image, seed=args.seed, pipeline_type=args.trellis2_resolution)[0]
    mesh.simplify(16777216)
    return o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=mesh.layout, voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=1000000, texture_size=1024,
        remesh=True, remesh_band=1, remesh_project=0,
    )


def read_mesh(path):
    import numpy as np
    import trimesh

    scene = trimesh.load(str(path), force="scene", process=False)
    # Older trimesh versions expose scene concatenation through dump().
    mesh = scene.to_mesh() if hasattr(scene, "to_mesh") else scene.dump(concatenate=True)
    if not len(mesh.vertices) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"No valid triangle mesh in {path}")
    if not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError(f"Mesh has invalid surface area in {path}")
    return mesh


def export_glb(glb, destination):
    if glb is None:
        raise ValueError("The pipeline did not return a GLB")
    with NamedTemporaryFile(dir=destination.parent, suffix=".glb", delete=False) as stream:
        temp = Path(stream.name)
    try:
        glb.export(str(temp))
        mesh = read_mesh(temp)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    return len(mesh.vertices), len(mesh.faces)


def run_group(args, plan):
    model = GROUPS[args.group]
    checkpoint = (args.checkpoint or Path(os.environ.get(
        "MODEL_CHECKPOINT", str(args.project_root / CHECKPOINTS[model])
    ))).resolve()
    config = checkpoint if model == "sam3d" else checkpoint / "pipeline.json"
    if not config.is_file():
        raise FileNotFoundError(f"Local model configuration missing at {config}")
    if model != "sam3d":
        for reference in read_json(config)["args"]["models"].values():
            prefix = checkpoint / reference
            for suffix in (".json", ".safetensors"):
                if not Path(f"{prefix}{suffix}").is_file():
                    raise FileNotFoundError(f"Local checkpoint file missing at {prefix}{suffix}")

    settings = {"group": args.group, "inference_seed": args.seed, "checkpoint": str(checkpoint)}
    if args.group == "trellis-multi":
        settings["multi_mode"] = args.multi_mode
    if model == "trellis2":
        settings["pipeline_type"] = args.trellis2_resolution or read_json(config)["args"]["default_pipeline_type"]
    group_root = args.output_root / args.group
    write_json(group_root / "run.json", settings, immutable=True)

    pipeline = None
    errors = []
    for case in args.case or CASES:
        case_output = group_root / case
        report = case_output / "export.json"
        glb = case_output / "mesh.glb"
        if not args.overwrite and glb.is_file() and report.is_file() and read_json(report)["status"] == "ok":
            print(f"{args.group}/{case} already complete", flush=True)
            continue
        case_output.mkdir(parents=True, exist_ok=True)
        views = plan["cases"][case]
        inputs = views["multi"] if args.group == "trellis-multi" else [views["single"]]
        result = dict(settings, model=case, views=inputs, mask_background_hex="#F5F8FB")
        start = perf_counter()
        try:
            if pipeline is None:
                pipeline = load_pipeline(model, checkpoint)
            output = generate_glb(pipeline, args.group, [args.data_root / v["file"] for v in inputs], args)
            vertices, triangles = export_glb(output, glb)
            result.update(status="ok", vertices=vertices, triangles=triangles)
        except Exception as exc:
            errors.append(case)
            result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        result["seconds"] = perf_counter() - start
        write_json(report, result)
        print(f"{args.group}/{case} {result['status']} ({result['seconds']:.1f}s)"
              + (f" | {result['error']}" if "error" in result else ""), flush=True)
    if errors:
        raise RuntimeError(f"{args.group} failed for {', '.join(errors)}")


def surface_distances(predicted, truth, count, seed):
    """Project 2's utils.geometry.surface_distances protocol."""
    from scipy.spatial import cKDTree
    import trimesh

    p, _ = trimesh.sample.sample_surface(predicted, count, seed=seed)
    y, _ = trimesh.sample.sample_surface(truth, count, seed=seed)
    forward = cKDTree(y).query(p, workers=1)[0]
    backward = cKDTree(p).query(y, workers=1)[0]
    return {"cd": float((forward.mean() + backward.mean()) / 2),
            "hd": float(max(forward.max(), backward.max()))}


def align_to_truth(mesh, truth, seed):
    import numpy as np
    from scipy.spatial import cKDTree
    import trimesh

    # Use different samples for fitting and for metric reporting.
    source, _ = trimesh.sample.sample_surface(mesh, 4096, seed=seed + 1)
    target, _ = trimesh.sample.sample_surface(truth, 4096, seed=seed + 2)
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    a, b = source - source_center, target - target_center
    _, _, source_axes = np.linalg.svd(a, full_matrices=False)
    _, _, target_axes = np.linalg.svd(b, full_matrices=False)
    scale = np.linalg.norm(b) / np.linalg.norm(a)
    tree = cKDTree(target)
    best_score = float("inf")
    best = None
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            rotation = target_axes.T @ (np.eye(3)[list(order)] * signs) @ source_axes
            if np.linalg.det(rotation) < 0:
                continue
            initial = np.eye(4)
            initial[:3, :3] = scale * rotation
            initial[:3, 3] = target_center - initial[:3, :3] @ source_center
            transform, fitted, _ = trimesh.registration.icp(
                source, target, initial=initial, reflection=False, scale=True, max_iterations=25,
            )
            score = (tree.query(fitted)[0].mean() + cKDTree(fitted).query(target)[0].mean()) / 2
            if score < best_score:
                best_score, best = score, transform
    if best is None or not np.isfinite(best).all():
        raise ValueError("Similarity alignment failed")
    return mesh.copy().apply_transform(best), best


def evaluate(args, plan):
    import numpy as np
    import trimesh
    import yaml

    project = args.project2_root
    manifest = read_json(project / "data/vmr/manifest.json")
    benchmark = read_json(project / "data/vmr/exp_cases.json")
    config = yaml.safe_load((project / "main/config.yaml").read_text())
    rows = {row["model"]: row for row in manifest["models"]}
    count, seed = benchmark["metric_samples"], config["inference"]["seed"]
    gt_root = args.gt_root or project / "data/vmr/prepared"
    geometries = {case: gt_root / rows[case]["cache"] / "geometry.npz" for case in CASES}
    missing = [str(path) for path in geometries.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Project 2 GT geometry files:\n" + "\n".join(missing))

    metrics = {group: [] for group in GROUPS}
    errors = []
    for case, path in geometries.items():
        row = rows[case]
        center = np.asarray(row["center"])
        if not np.allclose(center, plan["cases"][case]["center_world"]):
            raise ValueError(f"Camera and Project 2 world centers differ for {case}")
        with np.load(path, allow_pickle=False) as data:
            truth = trimesh.Trimesh(data["gt_vertices"], data["gt_faces"], process=False)
        for group in GROUPS:
            directory = args.output_root / group / case
            glb = directory / "mesh.glb"
            report = directory / "export.json"
            status = read_json(report)["status"] if report.is_file() else "missing"
            result = dict(model=case, subset="multiview" if group == "trellis-multi" else "single",
                          resolution="", status=status, cd="", hd="", connected_components="")
            if glb.is_file() and status == "ok":
                try:
                    raw = read_mesh(glb)
                    # Match geometric connectivity across GLB texture seams.
                    raw.merge_vertices(merge_tex=True, merge_norm=True)
                    aligned, transform = align_to_truth(raw, truth, seed)
                    result.update(surface_distances(aligned, truth, count, seed))
                    components = trimesh.graph.connected_components(
                        aligned.edges_unique, nodes=np.arange(len(aligned.vertices)),
                    )
                    result["connected_components"] = len(components)
                    aligned.export(directory / "mesh_model.ply")
                    world = aligned.copy()
                    world.vertices = aligned.vertices * row["world_scale"] + center
                    world.export(directory / "mesh_world.ply")
                    write_json(directory / "evaluation.json", dict(
                        result, alignment=ALIGNMENT, transform_raw_to_model=transform.tolist(),
                        world_scale=row["world_scale"], center=row["center"], samples=count,
                        metric_seed=seed, gt_geometry=str(path),
                    ))
                except Exception as exc:
                    result.update(status="evaluation_failed", cd="", hd="", connected_components="")
                    errors.append(f"{group}/{case}: {exc}")
            elif status == "ok":
                result["status"] = "missing"
            metrics[group].append(result)
            print(f"{group}/{case} {result['status']}", flush=True)

    for group, records in metrics.items():
        if (args.output_root / group).is_dir():
            write_metrics(args.output_root / group / "metrics.csv", METRIC_FIELDS, records)
    write_metrics(args.output_root / "metrics.csv", (*METRIC_FIELDS, "group", "alignment"), [
        dict(record, group=group, alignment=ALIGNMENT)
        for group, records in metrics.items() for record in records
    ])
    if errors:
        raise RuntimeError("Some meshes could not be evaluated:\n" + "\n".join(errors))


def write_metrics(path, fields, rows):
    with NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output-root", type=Path, default=ROOT / "runs/vmr-3d-benchmark",
                        help="Directory for inputs and exported results (default: runs/vmr-3d-benchmark)")
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--data-root", type=Path, default=BENCHMARK_VIEWS,
                           help="Directory with case PNGs (default: data/vmr/benchmark_views)")
    selection.add_argument("--input-plan", type=Path, help="Use the ordered views recorded in this JSON file")
    selection.add_argument("--selection-seed", type=int, help="Seed for a new input plan (default: 42)")
    selection.add_argument("--multi-views", type=int, choices=range(2, 21),
                           help="Number of views in a new input plan (default: 4)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", parents=[common, selection], help="Write the shared, reproducible view plan")
    infer = commands.add_parser("infer", parents=[common, selection], help="Run one group")
    infer.add_argument("group", choices=GROUPS)
    infer.add_argument("--case", action="append", choices=CASES, help="Repeat to select particular cases")
    infer.add_argument("--seed", type=int, default=42)
    infer.add_argument("--checkpoint", type=Path)
    infer.add_argument("--overwrite", action="store_true")
    infer.add_argument("--multi-mode", choices=("stochastic", "multidiffusion"), default="stochastic")
    infer.add_argument("--trellis2-resolution", choices=("512", "1024", "1024_cascade", "1536_cascade"))
    scoring = commands.add_parser("evaluate", parents=[common], help="Score exported meshes against Project 2 GT")
    scoring.add_argument("--project2-root", type=Path, default=ROOT)
    scoring.add_argument("--gt-root", type=Path, help="GT geometry cache (default: data/vmr/prepared)")
    args = parser.parse_args()

    args.project_root = Path(os.environ.get("PROJECT_ROOT", ROOT))
    plan_file = args.output_root / "inputs.json"
    if args.command == "evaluate":
        evaluate(args, read_json(plan_file))
        return

    source = args.input_plan or (plan_file if plan_file.exists() else None)
    if source is None and args.data_root.resolve() == BENCHMARK_VIEWS:
        source = BENCHMARK_PLAN
    if source is None:
        selection_seed = 42 if args.selection_seed is None else args.selection_seed
        plan = input_plan(args.data_root, selection_seed, args.multi_views or 4)
    else:
        plan = read_json(source)
        if (
            (args.selection_seed is not None and args.selection_seed != plan["selection_seed"])
            or (args.multi_views is not None and args.multi_views != plan["multi_views"])
        ):
            parser.error("The selection options differ from the saved plan. Use a new --output-root to select new views.")
        verify_input_plan(plan, args.data_root)
    write_json(plan_file, plan, immutable=True)
    if args.command == "plan":
        print(plan_file)
    else:
        run_group(args, plan)


if __name__ == "__main__":
    main()
