#!/usr/bin/env python3
import blenderproc as bproc
# BlenderProc rendering pipeline — 2D composite approach.
# Phase 1: Render RGBA sprites per tool class (transparent background).
# Phase 2: Composite sprites onto random backgrounds with exact bbox annotations.
# Run via: uv run blenderproc run scripts/render.py

import argparse
import json
import logging
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bpy
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Phase 1: Sprite rendering (BlenderProc)
# ---------------------------------------------------------------------------

def setup_scene(resolution: List[int]) -> None:
    bproc.init()
    bproc.camera.set_resolution(resolution[0], resolution[1])
    bpy.context.scene.render.film_transparent = True  # transparent BG → alpha channel

    # bproc.init() already selects the GPU device — just tell Cycles to use it
    bpy.context.scene.cycles.device = "GPU"
    logger.info("GPU rendering enabled")

    logger.info(f"Scene initialized {resolution[0]}x{resolution[1]}, transparency enabled")


def load_tool_mesh(obj_path: str) -> List:
    try:
        meshes = bproc.loader.load_obj(obj_path)
        for mesh in meshes:
            materials = mesh.get_materials()
            if not materials:
                mat = bproc.material.create("tool_material")
                mesh.replace_materials(mat)
                materials = [mat]
            for mat in materials:
                mat.set_principled_shader_value("Metallic", random.uniform(0.3, 0.9))
                mat.set_principled_shader_value("Roughness", random.uniform(0.1, 0.7))
        return meshes
    except Exception as e:
        logger.error(f"Failed to load mesh {obj_path}: {e}")
        return []


def _color_temperature_to_rgb(kelvin: float) -> Tuple[float, float, float]:
    kelvin = max(1000, min(40000, kelvin))
    temp = kelvin / 100
    r = 1.0 if temp <= 66 else max(0.0, min(1.0, (temp - 60) ** -0.13320476))
    if temp <= 66:
        g = 0.39008157 * math.log(temp) - 0.39012588
    else:
        g = 0.54320678 * math.log(temp - 60) - 1.19625408
    g = max(0.0, min(1.0, g))
    b = 1.0 if temp >= 66 else (0.0 if temp <= 19 else max(0.0, min(1.0, (temp - 10) ** -0.25006644)))
    return (r, g, b)


def _sphere_point(distance: float, theta_deg: float, phi_deg: float) -> np.ndarray:
    theta, phi = np.radians(theta_deg), np.radians(phi_deg)
    return np.array([
        distance * np.sin(theta) * np.cos(phi),
        distance * np.cos(theta),
        distance * np.sin(theta) * np.sin(phi),
    ])


def render_sprite(mesh_path: str, config: dict) -> Optional[np.ndarray]:
    """Render one RGBA sprite (H, W, 4) with transparent background, or None on failure."""
    try:
        tool_objs = load_tool_mesh(mesh_path)
        if not tool_objs:
            return None

        # Random pose
        for obj in tool_objs:
            obj.set_location([0, 0, 0])
            obj.set_rotation_euler([random.uniform(0, 2 * np.pi) for _ in range(3)])

        # Random camera on sphere
        dist = random.uniform(
            config["render"]["camera_distance_range"][0],
            config["render"]["camera_distance_range"][1],
        )
        cam_pos = _sphere_point(dist, random.uniform(10, 85), random.uniform(0, 360))
        cam_matrix = bproc.math.build_transformation_mat(
            cam_pos, bproc.camera.rotation_from_forward_vec(-cam_pos)
        )
        bproc.utility.reset_keyframes()
        bproc.camera.add_camera_pose(cam_matrix)

        # Random area light
        light = bproc.types.Light()
        light.set_type("AREA")
        light.set_location(_sphere_point(dist * 0.8, random.uniform(10, 80), random.uniform(0, 360)))
        light.set_energy(random.uniform(
            config["render"]["light_intensity_range"][0],
            config["render"]["light_intensity_range"][1],
        ))
        light.set_color(list(_color_temperature_to_rgb(random.uniform(4000, 6500))))

        data = bproc.renderer.render()

        light.delete()
        for obj in tool_objs:
            obj.delete()

        if "colors" not in data:
            return None

        arr = data["colors"][0]  # float32 (H, W, 3 or 4)
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)

        if arr.shape[2] == 4:
            return arr  # RGBA from transparent render

        # Fallback if alpha not returned: derive mask from near-black background
        # (transparent pixels render as black with film_transparent)
        alpha = np.where(arr.sum(axis=2) > 15, 255, 0).astype(np.uint8)
        return np.dstack([arr, alpha])

    except Exception as e:
        logger.error(f"Sprite render failed: {e}")
        return None


def render_sprites_for_class(
    class_name: str, mesh_path: str, sprites_dir: Path, config: dict, n_sprites: int
) -> int:
    from PIL import Image

    out_dir = sprites_dir / class_name
    out_dir.mkdir(parents=True, exist_ok=True)

    saved, attempts = 0, 0
    while saved < n_sprites and attempts < n_sprites * 4:
        attempts += 1
        arr = render_sprite(mesh_path, config)
        if arr is None:
            continue

        sprite = Image.fromarray(arr, "RGBA")

        # Skip sprites where the tool barely appears (too small / off-screen)
        alpha_coverage = (arr[:, :, 3] > 10).sum() / (arr.shape[0] * arr.shape[1])
        if alpha_coverage < 0.01:
            logger.debug(f"{class_name}: sprite {saved} had <1% tool coverage, skipping")
            continue

        sprite.save(out_dir / f"{saved:03d}.png")
        saved += 1
        if saved % 10 == 0:
            logger.info(f"  {class_name}: {saved}/{n_sprites} sprites rendered")

    logger.info(f"Rendered {saved}/{n_sprites} sprites for {class_name}")
    return saved


def render_all_sprites(config: dict, classes_filter: Optional[List[str]] = None) -> None:
    """Phase 1: render RGBA sprites for all classes into data/sprites/."""
    setup_scene(config["render"]["resolution"])

    meshes_dir = Path(config["paths"]["meshes_dir"])
    sprites_dir = Path(config["paths"]["synthetic_dir"]).parent / "sprites"
    n_sprites = config["render"].get("sprites_per_class", 50)

    for class_info in config["classes"]:
        slug = class_info["slug"]
        if classes_filter and slug not in classes_filter:
            continue
        mesh_path = meshes_dir / slug / "model.obj"
        if not mesh_path.exists():
            logger.warning(f"No mesh for {slug}, skipping")
            continue
        render_sprites_for_class(slug, str(mesh_path), sprites_dir, config, n_sprites)

    bproc.clean_up()
    logger.info(f"Sprites saved to {sprites_dir}")


# ---------------------------------------------------------------------------
# Phase 2: 2D compositing (pure PIL — no BlenderProc)
# ---------------------------------------------------------------------------

def _make_procedural_background(width: int, height: int) -> np.ndarray:
    """Gradient + noise background when no photo backgrounds are available."""
    color_a = np.array([random.randint(40, 210)] * 3, dtype=np.float32)
    color_b = np.array([random.randint(40, 210)] * 3, dtype=np.float32)
    grad = np.linspace(0, 1, height)[:, None, None]
    bg = (color_a * (1 - grad) + color_b * grad).astype(np.uint8)
    bg = np.broadcast_to(bg, (height, width, 3)).copy()
    noise = np.random.randint(-25, 25, (height, width, 3))
    return np.clip(bg.astype(np.int32) + noise, 0, 255).astype(np.uint8)


def composite_dataset(config: dict, classes_filter: Optional[List[str]] = None) -> None:
    """Phase 2: composite sprites onto backgrounds, write images + COCO JSON."""
    from PIL import Image

    sprites_dir = Path(config["paths"]["synthetic_dir"]).parent / "sprites"
    synthetic_dir = Path(config["paths"]["synthetic_dir"])
    images_dir = synthetic_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    # Background photos — put real workshop photos in backgrounds/photos/
    bg_photo_dir = Path(config["paths"]["backgrounds_dir"]) / "photos"
    bg_photos: List[Path] = []
    if bg_photo_dir.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            bg_photos.extend(bg_photo_dir.glob(ext))
    if bg_photos:
        logger.info(f"Found {len(bg_photos)} background photos")
    else:
        logger.info("No background photos found — using procedural backgrounds")

    W, H = config["render"]["resolution"]
    images_per_class = config["render"]["images_per_class"]
    scale_range = config["render"].get("composite_scale_range", [0.15, 0.65])

    all_images: List[dict] = []
    all_annotations: List[dict] = []
    ann_id = 0

    for class_idx, class_info in enumerate(config["classes"]):
        slug = class_info["slug"]
        if classes_filter and slug not in classes_filter:
            continue

        sprite_paths = sorted((sprites_dir / slug).glob("*.png")) if (sprites_dir / slug).exists() else []
        if not sprite_paths:
            logger.warning(f"No sprites found for {slug}, skipping")
            continue

        logger.info(f"Compositing {images_per_class} images for {slug}")

        for i in range(images_per_class):
            # Background
            if bg_photos:
                bg_img = Image.open(random.choice(bg_photos)).convert("RGB").resize((W, H), Image.LANCZOS)
            else:
                bg_img = Image.fromarray(_make_procedural_background(W, H), "RGB")

            # Random sprite
            sprite = Image.open(random.choice(sprite_paths)).convert("RGBA")

            # Scale so tool occupies scale_range fraction of the image width
            scale = random.uniform(scale_range[0], scale_range[1])
            longest = max(sprite.width, sprite.height)
            sw = int(sprite.width * scale * W / longest)
            sh = int(sprite.height * scale * W / longest)
            if sw < 10 or sh < 10:
                continue
            sprite = sprite.resize((sw, sh), Image.LANCZOS)

            # Random horizontal flip
            if random.random() < 0.5:
                sprite = sprite.transpose(Image.FLIP_LEFT_RIGHT)

            # Random position — keep tool fully within image
            x0 = random.randint(0, max(0, W - sw))
            y0 = random.randint(0, max(0, H - sh))

            # Composite using alpha mask
            bg_img.paste(sprite, (x0, y0), mask=sprite.split()[3])

            img_name = f"{slug}_{i:03d}.jpg"
            bg_img.save(images_dir / img_name, quality=92)

            all_images.append({
                "id": len(all_images),
                "file_name": img_name,
                "width": W,
                "height": H,
            })
            all_annotations.append({
                "id": ann_id,
                "image_id": len(all_images) - 1,
                "category_id": class_idx,
                "bbox": [x0, y0, sw, sh],  # exact — no projection approximation
                "area": sw * sh,
                "iscrowd": 0,
            })
            ann_id += 1

        logger.info(f"Done: {slug}")

    coco = {
        "info": {"description": "Synthetic tool dataset (2D composite)", "version": "1.0"},
        "licenses": [],
        "images": all_images,
        "annotations": all_annotations,
        "categories": [
            {"id": i, "name": c["name"], "supercategory": "tool"}
            for i, c in enumerate(config["classes"])
        ],
    }
    ann_path = synthetic_dir / "coco_annotations.json"
    with open(ann_path, "w") as f:
        json.dump(coco, f, indent=2)
    logger.info(f"Saved {len(all_images)} images, {len(all_annotations)} annotations → {ann_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Render synthetic training data (2D composite)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--classes", default=None, help="Comma-separated class slugs to render")
    parser.add_argument(
        "--phase",
        choices=["sprites", "composite", "all"],
        default="all",
        help="sprites: render RGBA sprites only; composite: composite only; all: both (default)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    classes_filter = [c.strip() for c in args.classes.split(",")] if args.classes else None

    if args.phase in ("sprites", "all"):
        render_all_sprites(config, classes_filter)

    if args.phase in ("composite", "all"):
        # composite_dataset uses PIL which crashes inside Blender's bundled Python.
        # Run it separately: uv run python scripts/composite.py [--config ...] [--classes ...]
        import sys
        print(
            "\nERROR: The composite phase cannot run inside BlenderProc (PIL crashes Blender's Python).\n"
            "Run it separately:\n"
            "  uv run python scripts/composite.py [--config config.yaml] [--classes ...]\n"
            "or use the entry point:\n"
            "  uv run tool-composite [--config config.yaml] [--classes ...]\n",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
