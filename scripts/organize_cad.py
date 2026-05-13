#!/usr/bin/env python3
"""
Organize CAD files into the meshes/ directory structure.

Converts various CAD formats (STL, OBJ, STEP) to normalized OBJ meshes,
organized by tool class slug. Normalizes meshes by centering at origin
and scaling to unit bounding box.

Usage:
    uv run organize-cad                    # interactive mode (prompts for mappings)
    uv run organize-cad --mapping hex_key_set:cad/Hex*.stl --mapping cassette_lockring_tool:cad/Cassette*.stl
    uv run organize-cad --auto             # auto-detect and prompt for confirmation

Example mapping file (--mapping-file):
    hex_key_set: cad/Metric Allen Wrench_Hex Key Set - 1802360/files/allen_wrenches.stl
    cassette_lockring_tool: cad/Shimano Cassette Removal Tool - 2857584/files/shimano_cassette_removal_tool.stl
"""

import argparse
import logging
from pathlib import Path
from typing import Optional, Dict, List
import sys

import yaml
import trimesh

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_valid_slugs(config: dict) -> set:
    """Get all valid tool class slugs from config."""
    return {cls["slug"] for cls in config["classes"]}


def normalize_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """
    Normalize mesh by centering at origin and scaling to unit bounding box.

    Args:
        mesh: Input trimesh.Trimesh

    Returns:
        Normalized mesh (modified in-place)
    """
    # Center at origin
    centroid = mesh.centroid
    mesh.apply_translation(-centroid)

    # Scale to unit bounding box
    max_extent = mesh.extents.max()
    if max_extent > 0:
        mesh.apply_scale(1.0 / max_extent)

    return mesh


def process_cad_file(cad_path: str, class_slug: str, meshes_dir: Path, config: dict) -> bool:
    """
    Convert and organize a single CAD file.

    Args:
        cad_path: Path to CAD file (STL, OBJ, STEP)
        class_slug: Target class slug
        meshes_dir: Output meshes directory
        config: Config dict for validation

    Returns:
        True if successful, False otherwise
    """
    cad_file = Path(cad_path)

    # Validate class slug
    valid_slugs = get_valid_slugs(config)
    if class_slug not in valid_slugs:
        logger.error(f"Invalid class slug '{class_slug}'. Valid options: {', '.join(sorted(valid_slugs))}")
        return False

    # Check file exists
    if not cad_file.exists():
        logger.error(f"CAD file not found: {cad_path}")
        return False

    # Check format
    suffix = cad_file.suffix.lower()
    if suffix not in {".stl", ".obj", ".step", ".stp"}:
        logger.error(f"Unsupported format: {suffix}. Supported: .stl, .obj, .step, .stp")
        return False

    try:
        logger.info(f"Loading {cad_file.name} → {class_slug}...")
        mesh = trimesh.load(str(cad_file))

        # Handle meshes that are lists
        if isinstance(mesh, list):
            # Combine multiple meshes
            combined = trimesh.util.concatenate(mesh)
            mesh = combined

        # Normalize
        mesh = normalize_mesh(mesh)

        # Save to meshes/{class_slug}/model.obj
        output_dir = meshes_dir / class_slug
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "model.obj"

        mesh.export(str(output_path))
        logger.info(f"Saved to {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to process {cad_file}: {e}")
        return False


def interactive_mode(meshes_dir: Path, config: dict) -> int:
    """
    Interactive mode: scan cad/ dir and prompt user for class mappings.

    Returns:
        Number of successfully processed files
    """
    cad_dir = Path("cad")
    if not cad_dir.exists():
        logger.error("cad/ directory not found")
        return 0

    # Find all CAD files
    cad_files = []
    for suffix in {".stl", ".obj", ".step", ".stp"}:
        cad_files.extend(cad_dir.glob(f"**/*{suffix}"))

    if not cad_files:
        logger.warning("No CAD files found in cad/")
        return 0

    logger.info(f"Found {len(cad_files)} CAD file(s)")
    valid_slugs = sorted(get_valid_slugs(config))

    processed = 0
    for cad_file in sorted(cad_files):
        relative_path = cad_file.relative_to(cad_dir)
        print(f"\nFile: {relative_path}")
        print(f"Available class slugs:")
        for i, slug in enumerate(valid_slugs, 1):
            print(f"  {i:2d}. {slug}")

        while True:
            choice = input("Enter class slug (or skip): ").strip()
            if not choice:
                logger.info(f"Skipped {relative_path}")
                break
            if choice in valid_slugs:
                if process_cad_file(str(cad_file), choice, meshes_dir, config):
                    processed += 1
                break
            else:
                print(f"Invalid slug. Try again.")

    return processed


def main():
    parser = argparse.ArgumentParser(
        description="Organize CAD files into meshes/ directory with proper normalization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    parser.add_argument(
        "--mapping",
        action="append",
        dest="mappings",
        metavar="CLASS:PATH",
        help="Class slug to CAD file mapping (can use multiple times)"
    )
    parser.add_argument(
        "--mapping-file",
        type=str,
        help="YAML file with class → CAD path mappings"
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-detect CAD files and prompt for confirmation (experimental)"
    )

    args = parser.parse_args()

    # Load config
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        logger.error(f"Config file not found: {args.config}")
        return 1

    meshes_dir = Path(config["paths"]["meshes_dir"])
    meshes_dir.mkdir(parents=True, exist_ok=True)

    processed = 0

    # --mapping-file mode
    if args.mapping_file:
        logger.info(f"Loading mappings from {args.mapping_file}")
        try:
            with open(args.mapping_file, "r") as f:
                mappings = yaml.safe_load(f) or {}
            for class_slug, cad_path in mappings.items():
                if process_cad_file(cad_path, class_slug, meshes_dir, config):
                    processed += 1
        except Exception as e:
            logger.error(f"Failed to load mapping file: {e}")
            return 1

    # --mapping mode
    elif args.mappings:
        for mapping in args.mappings:
            try:
                class_slug, cad_path = mapping.split(":", 1)
                if process_cad_file(cad_path, class_slug.strip(), meshes_dir, config):
                    processed += 1
            except ValueError:
                logger.error(f"Invalid mapping format: {mapping} (use CLASS:PATH)")
                return 1

    # Interactive mode (default or --auto)
    else:
        processed = interactive_mode(meshes_dir, config)

    logger.info(f"Done. Processed {processed} file(s). Meshes saved to {meshes_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
