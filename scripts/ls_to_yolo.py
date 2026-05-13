#!/usr/bin/env python3
"""
Convert a Label Studio JSON export to YOLO-format labels.

Reads /data/local-files/?d=<path> image URLs and resolves them against
--images-root. Writes images + label .txt files to --out-dir/images/ and
--out-dir/labels/.

Usage:
    uv run ls-to-yolo \\
        --export data/real_tool_data/export/project-2-at-2026-05-11-15-16-aef5843e.json \\
        --images-root data/real_tool_data \\
        --config config_real.yaml \\
        --out-dir data/real
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_class_map(config: dict) -> dict[str, int]:
    """Return mapping from label name variants → class index."""
    mapping: dict[str, int] = {}
    for idx, cls in enumerate(config["classes"]):
        slug = cls["slug"]
        name = cls["name"]
        mapping[slug] = idx
        mapping[name] = idx
        mapping[name.lower()] = idx
        # "allen key set" → "allen_key_set"
        mapping[name.lower().replace(" ", "_")] = idx
    return mapping


def resolve_image_path(url: str, images_root: Path) -> Path | None:
    """Extract ?d= path from a local-files URL and resolve on disk."""
    parsed = urlparse(url if url.startswith("http") else "http://x" + url)
    qs = parse_qs(parsed.query)
    d = qs.get("d", [None])[0]
    if not d:
        return None
    return images_root / d


def convert(export_path: str, images_root: str, config_path: str, out_dir: str) -> None:
    config = load_config(config_path)
    class_map = build_class_map(config)

    images_root_path = Path(images_root)
    out_path = Path(out_dir)
    out_images = out_path / "images"
    out_labels = out_path / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    with open(export_path) as f:
        tasks = json.load(f)

    converted = skipped = boxes_written = boxes_skipped = 0

    for task in tasks:
        annotations = task.get("annotations", [])
        if not annotations:
            continue
        result = annotations[0].get("result", [])
        if not result:
            continue

        img_url = task.get("data", {}).get("image", "")
        src_path = resolve_image_path(img_url, images_root_path)
        if src_path is None or not src_path.exists():
            logger.warning(f"Image not found for task {task['id']}: {img_url}")
            skipped += 1
            continue

        yolo_lines = []
        for region in result:
            if region.get("type") != "rectanglelabels":
                continue
            val = region["value"]
            labels = val.get("rectanglelabels", [])
            if not labels:
                continue
            label = labels[0]
            cls_idx = class_map.get(label) if label in class_map else class_map.get(label.lower())
            if cls_idx is None:
                logger.warning(f"Unknown label '{label}' in task {task['id']} — skipping box")
                boxes_skipped += 1
                continue

            # LS gives x,y,w,h as percentages of image dimensions
            x_pct = val["x"]
            y_pct = val["y"]
            w_pct = val["width"]
            h_pct = val["height"]

            cx = (x_pct + w_pct / 2) / 100
            cy = (y_pct + h_pct / 2) / 100
            w = w_pct / 100
            h = h_pct / 100

            yolo_lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            boxes_written += 1

        if not yolo_lines:
            skipped += 1
            continue

        dest_img = out_images / src_path.name
        shutil.copy2(src_path, dest_img)

        label_path = out_labels / (src_path.stem + ".txt")
        label_path.write_text("\n".join(yolo_lines))

        converted += 1

    logger.info(f"Converted {converted} images ({boxes_written} boxes), skipped {skipped} tasks, {boxes_skipped} unknown-class boxes")
    logger.info(f"Output: {out_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Convert Label Studio JSON export to YOLO labels")
    parser.add_argument("--export", required=True, help="Path to Label Studio JSON export file")
    parser.add_argument("--images-root", required=True, help="Host path that is LS_LOCAL_FILES_ROOT")
    parser.add_argument("--config", default="config_real.yaml", help="Config YAML with class list")
    parser.add_argument("--out-dir", default="data/real", help="Output directory for images/ and labels/")
    args = parser.parse_args()

    convert(args.export, args.images_root, args.config, args.out_dir)


if __name__ == "__main__":
    main()
