"""Render VMR contour reconstructions or 3D generation benchmark results.

Run python -m scripts.exp_render after scripts.exp_eval. Rendering uses
Polyscope 2.6.1 with an OpenGL EGL backend, Pillow, and Matplotlib for the
DejaVu Sans labels.

Pass --benchmark-root to render evaluated model-space meshes and ground truth
from a VMR 3D generation benchmark directory.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

from utils.paths import VMR_DATA, VMR_MANIFEST, project_output


RESOLUTION = 1024
SCENE_LENGTH = 2 * math.sqrt(3)
CAMERA_UP = np.array((0.0, 0.0, 1.0))
CAMERA_POSITION = np.array((-4.0, -1.5, 1.8))
RECONSTRUCTION_COLOR = (0.62, 0.82, 1.0)
REFERENCE_COLOR = (0.73, 0.75, 0.77)
BENCHMARK_GROUPS = ("sam3d", "trellis-single", "trellis-multi", "trellis2")


def read_exports(export_root):
    with (export_root / "metrics.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = [row for row in reader if row["resolution"] == str(RESOLUTION)]
        legacy_export = "variant" in (reader.fieldnames or ())

    galleries = {}
    for split, subset in (("train", "train"), ("test", "dense")):
        mesh_root = export_root / subset
        if legacy_export and split == "test":
            mesh_root = export_root / "test" / "full_contour"
        cases = [row["model"] for row in rows if row["subset"] == subset and row["status"] == "ok"]
        if len(cases) != 10 or len(set(cases)) != 10:
            raise ValueError(f"Expected ten distinct {RESOLUTION}³ reconstructions for {subset}")
        galleries[split] = {
            model: mesh_root / model / str(RESOLUTION) / "mesh_model.ply" for model in cases
        }
    return galleries


def initialize_renderer(size):
    import polyscope as ps

    ps.set_program_name("VMR contour reconstruction")
    ps.set_use_prefs_file(False)
    ps.set_allow_headless_backends(True)
    ps.set_up_dir("z_up")
    ps.init("openGL3_egl")
    ps.set_window_size(size, size)
    ps.set_SSAA_factor(2)
    ps.set_background_color((1.0, 1.0, 1.0))
    ps.set_ground_plane_mode("none")
    ps.set_view_projection_mode("orthographic")
    # Match the scale and camera of the report across all reconstructed and reference meshes.
    ps.set_automatically_compute_scene_extents(False)
    ps.set_bounding_box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    ps.set_length_scale(SCENE_LENGTH)
    return ps


def label_font(size):
    from matplotlib import font_manager

    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    return ImageFont.truetype(path, size=size)


def load_reference(path):
    with np.load(path, allow_pickle=False) as packed:
        return trimesh.Trimesh(packed["gt_vertices"], packed["gt_faces"], process=False)


def frame_meshes(meshes, panel_aspect, padding=1.10):
    direction = CAMERA_POSITION / np.linalg.norm(CAMERA_POSITION)
    right = np.cross(-direction, CAMERA_UP)
    right /= np.linalg.norm(right)
    up = np.cross(right, -direction)
    axes = (right, up, direction)
    vertices = np.concatenate([mesh.vertices for mesh in meshes])
    bounds = [(coordinates.min(), coordinates.max()) for coordinates in (vertices @ axis for axis in axes)]
    target = sum(mean(limits) * axis for limits, axis in zip(bounds, axes))
    width = bounds[0][1] - bounds[0][0]
    height = bounds[1][1] - bounds[1][0]
    view_height = padding * max(width, height * panel_aspect)
    fov = math.degrees(2 * math.atan(view_height / (4 * SCENE_LENGTH)))
    return 6.6 * direction + target, target, fov


def render_panel(renderer, mesh, color, camera, size, panel_height, destination):
    eye, target, fov = camera
    renderer.remove_all_structures()
    renderer.register_surface_mesh(
        "Vascular surface", mesh.vertices, mesh.faces, color=color,
        smooth_shade=True, edge_width=0, material="clay", back_face_policy="identical",
    )
    renderer.set_vertical_fov_degrees(fov)
    renderer.look_at_dir(eye, target, CAMERA_UP)
    pixels = renderer.screenshot_to_buffer(transparent_bg=False, include_UI=False)
    if pixels.shape[:2] != (size, size):
        raise RuntimeError(f"Unexpected framebuffer size for {destination}: {pixels.shape}")

    image = Image.fromarray(pixels).convert("RGB")
    ys, xs = np.nonzero(np.asarray(image).min(axis=2) < 230)
    inset = (size - panel_height) // 2
    if (
        not len(xs)
        or xs.min() <= 0
        or xs.max() >= size - 1
        or ys.min() <= inset
        or ys.max() >= inset + panel_height - 1
    ):
        raise RuntimeError(f"Rendered mesh is empty or cropped: {destination}")

    image.save(destination, dpi=(300, 300))
    return image.crop((0, inset, size, inset + panel_height))


def render_gallery(renderer, meshes, caches, output, split, size):
    def scaled(pixels):
        return round(size * pixels / 218)

    panel_height = scaled(191)
    panel_padding = scaled(9)
    font = label_font(scaled(26))

    tile_width = 2 * size + 2 * panel_padding
    tile_height = panel_height + scaled(33)
    gallery = Image.new("RGB", (5 * tile_width, 2 * tile_height + scaled(4)), "white")
    labels = ImageDraw.Draw(gallery)
    panels = output / split
    panels.mkdir(parents=True, exist_ok=True)

    for index, (model, mesh_path) in enumerate(meshes.items()):
        prediction = trimesh.load(mesh_path, force="mesh", process=False)
        reference = load_reference(caches[model])
        camera = frame_meshes((prediction, reference), 218 / 191)

        row, col = divmod(index, 5)
        x = col * tile_width
        y = row * (tile_height + scaled(4))
        labels.text((x + tile_width // 2, y + scaled(15)), model.split("_")[0],
                    fill="#263746", font=font, anchor="mm")
        comparison = (
            ("reconstruction", prediction, RECONSTRUCTION_COLOR),
            ("reference", reference, REFERENCE_COLOR),
        )
        for column, (kind, mesh, color) in enumerate(comparison):
            image = render_panel(renderer, mesh, color, camera, size, panel_height,
                                 panels / f"{model}-{kind}.png")
            gallery.paste(image, (x + panel_padding + column * size, y + scaled(29)))

    destination = output / f"exp13-{split}.png"
    gallery.save(destination, dpi=(300, 300))
    print(f"{split}: {len(meshes)} cases, {size} × {size} px per panel -> {destination}", flush=True)


def render_benchmark(renderer, root, caches, output, size):
    cases = json.loads((root / "inputs.json").read_text())["cases"]
    if not cases:
        raise ValueError(f"No cases listed in {root / 'inputs.json'}")

    columns = ("reference", *BENCHMARK_GROUPS)
    paths = {
        case: (caches[case],
               *(root / group / case / "mesh_model.ply" for group in BENCHMARK_GROUPS))
        for case in cases
    }
    missing = [str(path) for case_paths in paths.values() for path in case_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing evaluated benchmark geometry:\n" + "\n".join(missing))

    for column in columns:
        (output / column).mkdir(parents=True, exist_ok=True)

    for row, (case, (reference_path, *mesh_paths)) in enumerate(paths.items()):
        meshes = [load_reference(reference_path)]
        meshes.extend(trimesh.load(path, force="mesh", process=False) for path in mesh_paths)
        # Keep framing tied to GT and leave room for predictions beyond its bounds.
        camera = frame_meshes((meshes[0],), 1.0, padding=1.25)
        for column, mesh in zip(columns, meshes):
            color = REFERENCE_COLOR if column == "reference" else RECONSTRUCTION_COLOR
            render_panel(renderer, mesh, color, camera, size, size, output / column / f"{case}.png")
        print(f"Benchmark {row + 1}/{len(cases)}: {case}", flush=True)

    save_benchmark_comparisons(output, cases)
    print(f"{len(cases)} cases, {len(columns)} columns, {size} × {size} px per panel -> {output / 'benchmark.png'}",
          flush=True)


def save_benchmark_comparisons(output, cases):
    columns = ("reference", *BENCHMARK_GROUPS)
    labels = ("Ground truth", "SAM 3D", "TRELLIS single", "TRELLIS multi", "TRELLIS 2")
    comparisons = output / "comparisons"
    comparisons.mkdir(parents=True, exist_ok=True)

    thumbnail = 320
    number_height = round(thumbnail * 33 / 218)
    label_height = 32
    row_height = number_height + label_height + thumbnail
    width = len(columns) * thumbnail
    sheet = Image.new("RGB", (width, len(cases) * row_height), "white")
    number_font = label_font(round(thumbnail * 26 / 218))
    model_font = label_font(19)
    ink = "#263746"

    for row, case in enumerate(cases):
        number = case.split("_")[0]
        comparison = Image.new("RGB", (width, row_height), "white")
        draw = ImageDraw.Draw(comparison)
        draw.text((width // 2, number_height // 2), number, fill=ink, font=number_font, anchor="mm")
        for index, (column, label) in enumerate(zip(columns, labels)):
            x = index * thumbnail
            draw.text((x + thumbnail // 2, number_height + label_height // 2), label,
                      fill=ink, font=model_font, anchor="mm")
            with Image.open(output / column / f"{case}.png") as panel:
                comparison.paste(panel.resize((thumbnail, thumbnail), Image.Resampling.LANCZOS),
                                 (x, number_height + label_height))
        comparison.save(comparisons / f"{number}.png", dpi=(300, 300))
        sheet.paste(comparison, (0, row * row_height))

    sheet.save(output / "benchmark.png", dpi=(300, 300))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--export-root", type=Path, default=Path("runs/exp_eval"),
                        help="Directory with metrics.csv and meshes from exp_eval or Exp13")
    source.add_argument("--benchmark-root", type=Path,
                        help="VMR 3D generation benchmark directory with evaluated mesh_model.ply files")
    parser.add_argument("--manifest", type=Path, default=VMR_MANIFEST)
    parser.add_argument("--data-root", "--gt-root", dest="gt_root", type=Path,
                        help="GT geometry cache (default: data/vmr/prepared or an existing benchmark gt_cache)")
    parser.add_argument("--output", type=Path,
                        help="Output directory inside the repository (default: runs/exp_render[/benchmark])")
    parser.add_argument("--size", type=int, default=2000, help="Width and height of each raw panel in pixels")
    args = parser.parse_args()
    if args.size < 32:
        parser.error("--size must be at least 32 pixels")

    gt_root = args.gt_root
    if gt_root is None and args.benchmark_root is not None:
        archived_gt = args.benchmark_root / "gt_cache"
        if archived_gt.is_dir():
            gt_root = archived_gt
    gt_root = gt_root or VMR_DATA
    manifest = json.loads(args.manifest.read_text())
    caches = {row["model"]: gt_root / row["cache"] / "geometry.npz" for row in manifest["models"]}

    if args.benchmark_root is not None:
        output = project_output(args.output or Path("runs/exp_render/benchmark"))
        render_benchmark(initialize_renderer(args.size), args.benchmark_root, caches, output, args.size)
        return

    galleries = read_exports(args.export_root)
    output = project_output(args.output or Path("runs/exp_render"))
    renderer = initialize_renderer(args.size)
    for split, meshes in galleries.items():
        render_gallery(renderer, meshes, caches, output, split, args.size)


if __name__ == "__main__":
    main()
