#!/usr/bin/env python3
"""
Phase 2 compositing: paste rendered RGBA sprites onto backgrounds and write
COCO annotations. Pure PIL/numpy — run with plain `uv run python`, not blenderproc.

    uv run python scripts/composite.py [--config config.yaml] [--classes slug1,slug2]
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _make_procedural_background(width: int, height: int) -> np.ndarray:
    color_a = np.array([random.randint(40, 210)] * 3, dtype=np.float32)
    color_b = np.array([random.randint(40, 210)] * 3, dtype=np.float32)
    grad = np.linspace(0, 1, height)[:, None, None]
    bg = (color_a * (1 - grad) + color_b * grad).astype(np.uint8)
    bg = np.broadcast_to(bg, (height, width, 3)).copy()
    noise = np.random.randint(-25, 25, (height, width, 3))
    return np.clip(bg.astype(np.int32) + noise, 0, 255).astype(np.uint8)


def composite_dataset(config: dict, classes_filter: Optional[List[str]] = None) -> None:
    from PIL import Image

    sprites_dir = Path(config["paths"]["synthetic_dir"]).parent / "sprites"
    synthetic_dir = Path(config["paths"]["synthetic_dir"])
    images_dir = synthetic_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    bg_photo_dir = Path(config["paths"]["backgrounds_dir"]) / "photos"
    bg_photos: List[Path] = []
    if bg_photo_dir.exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            bg_photos.extend(bg_photo_dir.glob(ext))
    if bg_photos:
        logger.info(f"Found {len(bg_photos)} background photos")
    else:
        logger.info("No background photos — using procedural backgrounds")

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
            if bg_photos:
                bg_img = Image.open(random.choice(bg_photos)).convert("RGB").resize((W, H), Image.LANCZOS)
            else:
                bg_img = Image.fromarray(_make_procedural_background(W, H), "RGB")

            sprite = Image.open(random.choice(sprite_paths)).convert("RGBA")

            scale = random.uniform(scale_range[0], scale_range[1])
            longest = max(sprite.width, sprite.height)
            sw = int(sprite.width * scale * W / longest)
            sh = int(sprite.height * scale * W / longest)
            if sw < 10 or sh < 10:
                continue
            sprite = sprite.resize((sw, sh), Image.LANCZOS)

            if random.random() < 0.5:
                sprite = sprite.transpose(Image.FLIP_LEFT_RIGHT)

            x0 = random.randint(0, max(0, W - sw))
            y0 = random.randint(0, max(0, H - sh))

            bg_img.paste(sprite, (x0, y0), mask=sprite.split()[3])

            img_name = f"{slug}_{i:03d}.jpg"
            bg_img.save(images_dir / img_name, quality=92)

            all_images.append({"id": len(all_images), "file_name": img_name, "width": W, "height": H})
            all_annotations.append({
                "id": ann_id,
                "image_id": len(all_images) - 1,
                "category_id": class_idx,
                "bbox": [x0, y0, sw, sh],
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


def main():
    parser = argparse.ArgumentParser(description="Composite sprites onto backgrounds (PIL phase)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--classes", default=None, help="Comma-separated class slugs")
    args = parser.parse_args()

    config = load_config(args.config)
    classes_filter = [c.strip() for c in args.classes.split(",")] if args.classes else None
    composite_dataset(config, classes_filter)


if __name__ == "__main__":
    main()
