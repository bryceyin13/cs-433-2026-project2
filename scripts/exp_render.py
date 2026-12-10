"""Render the report's training and held-out VMR reconstruction galleries.

Run python -m scripts.exp_render after scripts.exp_eval. Rendering uses
Polyscope 2.6.1 with an OpenGL EGL backend, Pillow, and Matplotlib for the
DejaVu Sans labels.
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
RECONSTRUCTION_COLOR = (0.62, 0.82, 1.0)
REFERENCE_COLOR = (0.73, 0.75, 0.77)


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


def render_gallery(renderer, meshes, caches, output, split, size):
    from matplotlib import font_manager

    def scaled(pixels):
        return round(size * pixels / 218)

    panel_height = scaled(191)
    panel_padding = scaled(9)
    inset = (size - panel_height) // 2
    font_path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    font = ImageFont.truetype(font_path, size=scaled(26))

    camera = np.array((-4.0, -1.5, 1.8))
    camera *= 6.6 / np.linalg.norm(camera)
    direction = camera / np.linalg.norm(camera)
    right = np.cross(-direction, CAMERA_UP)
    right /= np.linalg.norm(right)
    up = np.cross(right, -direction)
    axes = (right, up, direction)

    tile_width = 2 * size + 2 * panel_padding
    tile_height = panel_height + scaled(33)
    gallery = Image.new("RGB", (5 * tile_width, 2 * tile_height + scaled(4)), "white")
    labels = ImageDraw.Draw(gallery)
    panels = output / split
    panels.mkdir(parents=True, exist_ok=True)

    for index, (model, mesh_path) in enumerate(meshes.items()):
        prediction = trimesh.load(mesh_path, force="mesh", process=False)
        with np.load(caches[model], allow_pickle=False) as packed:
            reference = trimesh.Trimesh(packed["gt_vertices"], packed["gt_faces"], process=False)
        vertices = np.concatenate([prediction.vertices, reference.vertices])
        projected = [vertices @ axis for axis in axes]
        bounds = [(coordinate.min(), coordinate.max()) for coordinate in projected]
        target = sum(mean(limits) * axis for limits, axis in zip(bounds, axes))
        width = bounds[0][1] - bounds[0][0]
        height = bounds[1][1] - bounds[1][0]
        view_height = 1.10 * max(width, height * 218 / 191)
        fov = math.degrees(2 * math.atan(view_height / (4 * SCENE_LENGTH)))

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
            renderer.remove_all_structures()
            renderer.register_surface_mesh(
                "Vascular surface", mesh.vertices, mesh.faces, color=color,
                smooth_shade=True, edge_width=0, material="clay", back_face_policy="identical",
            )
            renderer.set_vertical_fov_degrees(fov)
            renderer.look_at_dir(camera + target, target, CAMERA_UP)
            pixels = renderer.screenshot_to_buffer(transparent_bg=False, include_UI=False)
            if pixels.shape[:2] != (size, size):
                raise RuntimeError(f"Unexpected framebuffer size for {model}: {pixels.shape}")

            image = Image.fromarray(pixels).convert("RGB")
            ys, xs = np.nonzero(np.asarray(image).min(axis=2) < 230)
            if (
                not len(xs)
                or xs.min() <= 0
                or xs.max() >= size - 1
                or ys.min() <= inset
                or ys.max() >= inset + panel_height - 1
            ):
                raise RuntimeError(f"Rendered mesh is empty or cropped: {model} {kind}")

            image.save(panels / f"{model}-{kind}.png", dpi=(300, 300))
            gallery.paste(image.crop((0, inset, size, inset + panel_height)),
                          (x + panel_padding + column * size, y + scaled(29)))

    destination = output / f"exp13-{split}.png"
    gallery.save(destination, dpi=(300, 300))
    print(f"{split}: {len(meshes)} cases, {size} × {size} px per panel -> {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-root", type=Path, default=Path("runs/exp_eval"),
                        help="Directory with metrics.csv and meshes from exp_eval or Exp13")
    parser.add_argument("--manifest", type=Path, default=VMR_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=VMR_DATA)
    parser.add_argument("--output", type=Path, default=Path("runs/exp_render"))
    parser.add_argument("--size", type=int, default=2000, help="Width and height of each raw panel in pixels")
    args = parser.parse_args()
    if args.size < 32:
        parser.error("--size must be at least 32 pixels")

    manifest = json.loads(args.manifest.read_text())
    caches = {row["model"]: args.data_root / row["cache"] / "geometry.npz" for row in manifest["models"]}
    galleries = read_exports(args.export_root)
    output = project_output(args.output)
    renderer = initialize_renderer(args.size)
    for split, meshes in galleries.items():
        render_gallery(renderer, meshes, caches, output, split, args.size)


if __name__ == "__main__":
    main()
