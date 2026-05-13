#!/usr/bin/env python3
"""
Training pipeline for synthetic data tool detector.
Converts COCO annotations to YOLO format, merges with real data, trains YOLOv8 model,
evaluates, and optionally fine-tunes on real data.
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import yaml
from ultralytics import YOLO


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_config(path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    return config


def coco_to_yolo(coco_json_path: str, images_dir: str, output_dir: str, config: dict) -> None:
    """
    Convert COCO format annotations to YOLO format.

    Args:
        coco_json_path: Path to COCO JSON annotations file
        images_dir: Directory containing images referenced in COCO JSON
        output_dir: Directory where converted labels and images will be saved
        config: Configuration dictionary with classes list
    """
    logger.info(f"Converting COCO annotations from {coco_json_path} to YOLO format...")

    # Create output directories
    output_path = Path(output_dir)
    labels_dir = output_path / "labels"
    images_output_dir = output_path / "images"
    labels_dir.mkdir(parents=True, exist_ok=True)
    images_output_dir.mkdir(parents=True, exist_ok=True)

    # Load COCO JSON
    with open(coco_json_path, "r") as f:
        coco_data = json.load(f)

    # Build category_id to class_index mapping using config classes order
    category_id_to_class_idx = {}
    for coco_cat in coco_data["categories"]:
        coco_cat_id = coco_cat["id"]
        coco_cat_name = coco_cat["name"]

        # Find matching class in config by name or slug
        class_idx = None
        for idx, cls in enumerate(config["classes"]):
            if cls["slug"] == coco_cat_name or cls["name"] == coco_cat_name:
                class_idx = idx
                break

        if class_idx is not None:
            category_id_to_class_idx[coco_cat_id] = class_idx
        else:
            logger.warning(f"Category '{coco_cat_name}' (id={coco_cat_id}) not found in config classes")

    # Create image_id to image_info mapping
    image_id_to_info = {}
    for img in coco_data["images"]:
        image_id_to_info[img["id"]] = img

    # Group annotations by image_id
    annotations_by_image = {}
    for ann in coco_data["annotations"]:
        image_id = ann["image_id"]
        if image_id not in annotations_by_image:
            annotations_by_image[image_id] = []
        annotations_by_image[image_id].append(ann)

    # Convert each image and its annotations
    images_dir = Path(images_dir)
    converted_count = 0
    skipped_count = 0

    for image_id, anns in annotations_by_image.items():
        if image_id not in image_id_to_info:
            logger.warning(f"Image ID {image_id} not found in COCO images list")
            continue

        img_info = image_id_to_info[image_id]
        img_filename = img_info["file_name"]
        img_path = images_dir / img_filename

        if not img_path.exists():
            logger.warning(f"Image file not found: {img_path}")
            skipped_count += 1
            continue

        # Get image dimensions
        img_width = img_info["width"]
        img_height = img_info["height"]

        # Convert annotations to YOLO format
        yolo_lines = []
        for ann in anns:
            coco_cat_id = ann["category_id"]

            # Skip if category not in mapping
            if coco_cat_id not in category_id_to_class_idx:
                continue

            class_idx = category_id_to_class_idx[coco_cat_id]

            # COCO bbox format: [x, y, w, h] in absolute pixels
            bbox = ann["bbox"]
            x, y, w, h = bbox

            # Convert to YOLO format: [cx, cy, w, h] normalized to 0-1
            cx = (x + w / 2) / img_width
            cy = (y + h / 2) / img_height
            norm_w = w / img_width
            norm_h = h / img_height

            yolo_lines.append(f"{class_idx} {cx:.6f} {cy:.6f} {norm_w:.6f} {norm_h:.6f}")

        # Write labels file
        label_filename = img_path.stem + ".txt"
        label_path = labels_dir / label_filename
        with open(label_path, "w") as f:
            f.write("\n".join(yolo_lines))

        # Copy image to output directory
        output_img_path = images_output_dir / img_filename
        shutil.copy2(str(img_path), str(output_img_path))

        converted_count += 1

    logger.info(f"Converted {converted_count} images, skipped {skipped_count}")


def merge_real_data(real_dir: str, dataset_dir: str) -> int:
    """
    Merge real data (images and labels) into dataset directory.

    Args:
        real_dir: Directory containing real/images and real/labels subdirectories
        dataset_dir: Target dataset directory

    Returns:
        Number of real images merged
    """
    real_path = Path(real_dir)
    real_images_dir = real_path / "images"
    real_labels_dir = real_path / "labels"
    dataset_path = Path(dataset_dir)
    dataset_images_dir = dataset_path / "images"
    dataset_labels_dir = dataset_path / "labels"

    # Check if real data exists
    if not real_images_dir.exists() or not real_labels_dir.exists():
        logger.info("No real data found, skipping merge")
        return 0

    # Ensure dataset directories exist
    dataset_images_dir.mkdir(parents=True, exist_ok=True)
    dataset_labels_dir.mkdir(parents=True, exist_ok=True)

    # Copy real images and labels
    merge_count = 0
    for img_file in real_images_dir.glob("*"):
        if img_file.is_file() and img_file.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            # Copy image
            dest_img = dataset_images_dir / img_file.name
            shutil.copy2(str(img_file), str(dest_img))

            # Copy corresponding label if it exists
            label_file = real_labels_dir / (img_file.stem + ".txt")
            if label_file.exists():
                dest_label = dataset_labels_dir / label_file.name
                shutil.copy2(str(label_file), str(dest_label))

            merge_count += 1

    logger.info(f"Merged {merge_count} real images into dataset")
    return merge_count


def split_dataset(dataset_dir: str, config: dict, ratios: Tuple[float, float, float] = (0.8, 0.15, 0.05)) -> None:
    """
    Split dataset into train/val/test sets and create data.yaml.

    Args:
        dataset_dir: Directory containing images/ and labels/ subdirectories
        config: Configuration dictionary with classes list
        ratios: Tuple of (train_ratio, val_ratio, test_ratio)
    """
    logger.info(f"Splitting dataset into train/val/test with ratios {ratios}")

    dataset_path = Path(dataset_dir)
    images_dir = dataset_path / "images"
    labels_dir = dataset_path / "labels"

    if not images_dir.exists():
        logger.error(f"Images directory not found: {images_dir}")
        return

    # List all images
    image_files = sorted([f for f in images_dir.glob("*")
                         if f.suffix.lower() in {".jpg", ".jpeg", ".png"}])

    if not image_files:
        logger.warning(f"No images found in {images_dir}")
        return

    logger.info(f"Found {len(image_files)} images")

    # Shuffle with seed for reproducibility
    np.random.seed(42)
    indices = np.random.permutation(len(image_files))
    image_files = [image_files[i] for i in indices]

    # Calculate split indices
    train_count = int(len(image_files) * ratios[0])
    val_count = int(len(image_files) * ratios[1])

    train_files = image_files[:train_count]
    val_files = image_files[train_count:train_count + val_count]
    test_files = image_files[train_count + val_count:]

    # Create train/val/test directories
    for split in ["train", "val", "test"]:
        (dataset_path / split / "images").mkdir(parents=True, exist_ok=True)
        (dataset_path / split / "labels").mkdir(parents=True, exist_ok=True)

    # Move files
    for img_file in train_files:
        label_file = labels_dir / (img_file.stem + ".txt")
        shutil.move(str(img_file), str(dataset_path / "train" / "images" / img_file.name))
        if label_file.exists():
            shutil.move(str(label_file), str(dataset_path / "train" / "labels" / label_file.name))

    for img_file in val_files:
        label_file = labels_dir / (img_file.stem + ".txt")
        shutil.move(str(img_file), str(dataset_path / "val" / "images" / img_file.name))
        if label_file.exists():
            shutil.move(str(label_file), str(dataset_path / "val" / "labels" / label_file.name))

    for img_file in test_files:
        label_file = labels_dir / (img_file.stem + ".txt")
        shutil.move(str(img_file), str(dataset_path / "test" / "images" / img_file.name))
        if label_file.exists():
            shutil.move(str(label_file), str(dataset_path / "test" / "labels" / label_file.name))

    logger.info(f"Split: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")

    # Remove old images and labels directories
    if images_dir.exists():
        shutil.rmtree(images_dir)
    if labels_dir.exists():
        shutil.rmtree(labels_dir)

    # Create data.yaml
    data_yaml_path = dataset_path / "data.yaml"

    # Get absolute paths
    dataset_abs_path = dataset_path.resolve()

    data_yaml_content = {
        "path": str(dataset_abs_path),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(config["classes"]),
        "names": {i: cls["slug"] for i, cls in enumerate(config["classes"])}
    }

    with open(data_yaml_path, "w") as f:
        yaml.dump(data_yaml_content, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Created data.yaml at {data_yaml_path}")


def train(data_yaml_path: str, config: dict) -> str:
    """
    Train YOLOv8 model on prepared dataset.

    Args:
        data_yaml_path: Path to data.yaml for training
        config: Configuration dictionary

    Returns:
        Path to best weights file
    """
    logger.info("Starting YOLOv8 training on synthetic data...")

    model_name = config["training"]["model"]
    epochs = config["training"]["epochs"]
    batch_size = config["training"]["batch_size"]
    imgsz = config["training"]["imgsz"]

    # Load base model
    model = YOLO(model_name)

    # Train
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        project="runs",
        name="synthetic",
        device=0,
        patience=10,
        save=True,
        save_period=10,
        # Augmentation — tools can be at any angle on a workbench
        degrees=45,
        flipud=0.5,
        perspective=0.0005,
        mixup=0.1,
        copy_paste=0.1,
        hsv_s=0.9,
    )

    # Get best weights path from actual save directory
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    logger.info(f"Training completed. Best weights: {best_weights}")

    return str(best_weights)


def evaluate(model_path: str, data_yaml_path: str) -> Dict:
    """
    Evaluate YOLOv8 model and print metrics.

    Args:
        model_path: Path to model weights
        data_yaml_path: Path to data.yaml

    Returns:
        Dictionary of evaluation metrics
    """
    logger.info(f"Evaluating model: {model_path}")

    model = YOLO(model_path)

    # Run validation
    results = model.val(data=data_yaml_path, device=0)

    # Extract metrics
    metrics = {
        "mAP50": results.box.map50,
        "mAP50_95": results.box.map,
    }

    # Per-class metrics
    class_aps = {}
    if hasattr(results, "box") and hasattr(results.box, "ap_class_index"):
        for i, ap in enumerate(results.box.ap_class_index):
            class_aps[f"class_{i}"] = float(ap) if ap is not None else 0.0

    logger.info(f"mAP50: {metrics['mAP50']:.4f}")
    logger.info(f"mAP50-95: {metrics['mAP50_95']:.4f}")

    if class_aps:
        logger.info("Per-class AP:")
        for cls_name, ap in class_aps.items():
            logger.info(f"  {cls_name}: {ap:.4f}")

    return metrics


def finetune(model_path: str, data_yaml_path: str, config: dict) -> Optional[str]:
    """
    Fine-tune model on real data.

    Args:
        model_path: Path to pre-trained model weights
        data_yaml_path: Path to data.yaml
        config: Configuration dictionary

    Returns:
        Path to best fine-tuned weights or None if no real data
    """
    # Check if real data exists
    real_dir = Path(config["paths"]["real_dir"])
    real_images_dir = real_dir / "images"

    if not real_images_dir.exists() or not list(real_images_dir.glob("*")):
        logger.info("No real data found, skipping fine-tuning")
        return None

    logger.info("Starting fine-tuning on real data...")

    epochs = config["training"]["fine_tune_epochs"]
    lr = config["training"]["fine_tune_lr"]

    # Load pre-trained model
    model = YOLO(model_path)

    # Fine-tune — small real dataset, crank augmentation
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        lr0=lr,
        project="runs",
        name="finetune",
        device=0,
        patience=5,
        save=True,
        save_period=5,
        resume=False,
        degrees=180,
        flipud=0.5,
        perspective=0.001,
        mixup=0.15,
        copy_paste=0.3,
        hsv_s=0.9,
        hsv_v=0.5,
        scale=0.7,
    )

    # Get best weights path from actual save directory
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    logger.info(f"Fine-tuning completed. Best weights: {best_weights}")

    return str(best_weights)


def prep(config: dict) -> None:
    """
    Prepare dataset: convert COCO to YOLO, merge real data, split into train/val/test.

    Args:
        config: Configuration dictionary
    """
    logger.info("=" * 60)
    logger.info("STAGE: Data Preparation")
    logger.info("=" * 60)

    synthetic_dir = config["paths"]["synthetic_dir"]
    real_dir = config["paths"]["real_dir"]
    dataset_dir = config["paths"]["dataset_dir"]

    # Convert synthetic COCO to YOLO
    coco_json = Path(synthetic_dir) / "coco_annotations.json"
    synthetic_images = Path(synthetic_dir) / "images"

    if coco_json.exists():
        coco_to_yolo(str(coco_json), str(synthetic_images), dataset_dir, config)
    else:
        logger.warning(f"COCO annotations not found at {coco_json}")

    # Merge real data
    if Path(real_dir).exists():
        merge_real_data(real_dir, dataset_dir)

    # Split dataset
    split_dataset(dataset_dir, config)

    logger.info("Data preparation complete!")


def train_stage(config: dict) -> str:
    """
    Train model on prepared dataset.

    Args:
        config: Configuration dictionary

    Returns:
        Path to best weights
    """
    logger.info("=" * 60)
    logger.info("STAGE: Training")
    logger.info("=" * 60)

    dataset_dir = config["paths"]["dataset_dir"]
    data_yaml_path = Path(dataset_dir) / "data.yaml"

    if not data_yaml_path.exists():
        logger.error(f"data.yaml not found at {data_yaml_path}. Run prep stage first.")
        return None

    best_weights = train(str(data_yaml_path), config)
    logger.info("Training complete!")

    return best_weights


def eval_stage(config: dict, model_path: str = None) -> Dict:
    """
    Evaluate model.

    Args:
        config: Configuration dictionary
        model_path: Path to model weights (if None, uses latest synthetic training)

    Returns:
        Metrics dictionary
    """
    logger.info("=" * 60)
    logger.info("STAGE: Evaluation")
    logger.info("=" * 60)

    if model_path is None:
        candidates = sorted(Path(".").rglob("runs/**/weights/best.pt"))
        model_path = str(candidates[-1]) if candidates else "runs/detect/synthetic/weights/best.pt"

    dataset_dir = config["paths"]["dataset_dir"]
    data_yaml_path = Path(dataset_dir) / "data.yaml"

    if not data_yaml_path.exists():
        logger.error(f"data.yaml not found at {data_yaml_path}. Run prep stage first.")
        return {}

    metrics = evaluate(model_path, str(data_yaml_path))
    logger.info("Evaluation complete!")

    return metrics


def finetune_stage(config: dict) -> Optional[str]:
    """
    Fine-tune model on real data.

    Args:
        config: Configuration dictionary

    Returns:
        Path to best fine-tuned weights or None
    """
    logger.info("=" * 60)
    logger.info("STAGE: Fine-tuning")
    logger.info("=" * 60)

    dataset_dir = config["paths"]["dataset_dir"]
    data_yaml_path = Path(dataset_dir) / "data.yaml"

    if not data_yaml_path.exists():
        logger.error(f"data.yaml not found at {data_yaml_path}. Run prep stage first.")
        return None

    candidates = sorted(Path(".").rglob("runs/**/weights/best.pt"))
    if not candidates:
        logger.error("No trained weights found under runs/. Run train stage first.")
        return None
    model_path = str(candidates[-1])
    best_weights = finetune(model_path, str(data_yaml_path), config)

    if best_weights:
        logger.info("Fine-tuning complete!")

    return best_weights


def main():
    parser = argparse.ArgumentParser(
        description="Training pipeline for synthetic data tool detector"
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    parser.add_argument(
        "--stage",
        choices=["prep", "train", "eval", "finetune", "all"],
        default="all",
        help="Training stage to run (default: all)"
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Run requested stage(s)
    if args.stage == "prep":
        prep(config)

    elif args.stage == "train":
        train_stage(config)

    elif args.stage == "eval":
        eval_stage(config)

    elif args.stage == "finetune":
        finetune_stage(config)

    elif args.stage == "all":
        logger.info("Running full training pipeline: prep → train → eval → finetune → eval")

        prep(config)
        best_synthetic_weights = train_stage(config)
        eval_stage(config, best_synthetic_weights)

        best_finetune_weights = finetune_stage(config)
        if best_finetune_weights:
            eval_stage(config, best_finetune_weights)

        logger.info("=" * 60)
        logger.info("Full pipeline complete!")
        logger.info("=" * 60)


if __name__ == "__main__":
    main()
