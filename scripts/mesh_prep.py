#!/usr/bin/env python3
"""
Mesh preparation pipeline for synthetic data tool detector.
Converts reference photos to 3D meshes using TripoSR, then normalizes them.
"""

import argparse
import logging
import os
from pathlib import Path
from typing import Optional

import sys

import rembg
import trimesh
import yaml
from PIL import Image


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    return config


def _ensure_triposr_on_path(config: dict) -> None:
    """Add TripoSR clone directory to sys.path if not already present."""
    tsr_dir = config.get("mesh_prep", {}).get("triposr_dir", "third_party/TripoSR")
    tsr_path = str(Path(tsr_dir).resolve())
    if tsr_path not in sys.path:
        sys.path.insert(0, tsr_path)


def convert_photo_to_mesh(photo_path: str, output_dir: str, config: dict) -> Optional[str]:
    """
    Convert a reference photo to 3D mesh using TripoSR.

    Args:
        photo_path: Path to input reference photo
        output_dir: Directory to save output mesh
        config: Configuration dictionary

    Returns:
        Path to saved mesh file (.obj) or None if conversion failed
    """
    try:
        import torch
        _ensure_triposr_on_path(config)
        from tsr.system import TSR

        logger.info(f"Converting {photo_path} to mesh...")

        os.makedirs(output_dir, exist_ok=True)

        # Load image and remove background
        image = Image.open(photo_path).convert("RGB")
        image_bytes = rembg.remove(image)

        # Load TripoSR model
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = TSR.from_pretrained(
            "stabilityai/TripoSR",
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        model.to(device)

        # Generate scene codes
        with torch.no_grad():
            scene_codes = model(image_bytes, device=device)

        # Extract mesh
        mesh = model.extract_mesh(scene_codes, has_vertex_color=False)[0]

        # Save as OBJ
        output_path = os.path.join(output_dir, "model.obj")
        mesh.export(output_path)
        logger.info(f"Saved mesh to {output_path}")

        return output_path

    except ImportError:
        logger.error(
            "TripoSR not found. Clone it: "
            "git clone https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR"
        )
        return None
    except Exception as e:
        logger.error(f"Failed to convert {photo_path}: {e}")
        return None


def normalize_mesh(obj_path: str) -> None:
    """
    Normalize mesh by centering and scaling to unit bounding box.

    Args:
        obj_path: Path to OBJ mesh file
    """
    try:
        logger.info(f"Normalizing mesh {obj_path}...")

        # Load mesh
        mesh = trimesh.load(obj_path)

        # Center at origin
        centroid = mesh.centroid
        mesh.apply_translation(-centroid)

        # Scale to unit bounding box
        max_extent = mesh.extents.max()
        if max_extent > 0:
            mesh.apply_scale(1.0 / max_extent)

        # Save in-place
        mesh.export(obj_path)
        logger.info(f"Normalized mesh saved to {obj_path}")

    except Exception as e:
        logger.error(f"Failed to normalize mesh {obj_path}: {e}")


def process_all(config: dict, force: bool = False, classes_filter: Optional[list] = None) -> None:
    """
    Process all reference photos to generate and normalize meshes.

    Args:
        config: Configuration dictionary
        force: If True, re-convert even if mesh already exists
        classes_filter: Optional list of class slugs to process
    """
    reference_dir = Path(config["paths"]["reference_photos_dir"])
    meshes_dir = Path(config["paths"]["meshes_dir"])

    # Build class slug set for filtering
    class_slugs = {cls["slug"] for cls in config["classes"]}
    if classes_filter:
        class_slugs = class_slugs.intersection(set(classes_filter))

    # Iterate through reference photos
    for photo_file in reference_dir.glob("**/*"):
        if not photo_file.is_file():
            continue

        # Check if file is an image
        if photo_file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue

        # Derive class name from filename stem
        class_name = photo_file.stem

        # Check if class is in filter
        if class_name not in class_slugs:
            logger.debug(f"Skipping {class_name} - not in classes filter")
            continue

        # Check if mesh already exists
        mesh_output_dir = meshes_dir / class_name
        mesh_path = mesh_output_dir / "model.obj"

        if mesh_path.exists() and not force:
            logger.info(f"Mesh for {class_name} already exists, skipping (use --force to override)")
            continue

        # Convert photo to mesh
        obj_path = convert_photo_to_mesh(str(photo_file), str(mesh_output_dir), config)

        if obj_path:
            # Normalize mesh
            normalize_mesh(obj_path)
            logger.info(f"Successfully processed {class_name}")
        else:
            logger.warning(f"Failed to process {class_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert reference photos to 3D meshes and normalize them"
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-convert meshes even if they already exist"
    )
    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="Comma-separated list of class slugs to process"
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Parse classes filter
    classes_filter = None
    if args.classes:
        classes_filter = [c.strip() for c in args.classes.split(",")]

    # Process all reference photos
    process_all(config, force=args.force, classes_filter=classes_filter)


if __name__ == "__main__":
    main()
