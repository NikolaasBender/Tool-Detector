# Training

Trains a YOLOv8 detection model on synthetic data, optionally fine-tuned on real annotated images.

## Prerequisites

- Rendered synthetic data in `data/synthetic/` (see [data_generation.md](data_generation.md))
- GPU with CUDA (training uses device 0)
- (Optional) Real annotated images for fine-tuning — see [Real Data](#real-data)

## Pipeline Stages

The training pipeline has four stages that can be run individually or all at once.

### Full pipeline

```bash
uv run tool-train --stage all
```

Runs: `prep` → `train` → `eval` → `finetune` → `eval`

Fine-tuning is skipped automatically if no real data is present.

---

### Stage: prep

Converts COCO annotations from the render pipeline to YOLO format, merges any real data, and splits everything into train/val/test.

```bash
uv run tool-train --stage prep
```

**Input:** `data/synthetic/coco_annotations.json`, `data/synthetic/images/`, `data/real/` (optional)

**Output:** `data/dataset/` with this layout:

```
data/dataset/
├── train/images/   ├── train/labels/
├── val/images/     ├── val/labels/
├── test/images/    ├── test/labels/
└── data.yaml
```

Split ratios: 80% train / 15% val / 5% test (shuffled with seed 42 for reproducibility).

---

### Stage: train

Trains YOLOv8 on the prepared dataset. Requires `prep` to have been run first.

```bash
uv run tool-train --stage train
```

**Input:** `data/dataset/data.yaml`

**Output:** `runs/detect/synthetic*/weights/best.pt`

Configured in `config.yaml` under `training:`:

```yaml
training:
  model: yolov8m.pt        # base weights (downloaded automatically)
  epochs: 100
  batch_size: 16
  imgsz: 640
```

Early stopping triggers after 10 epochs without improvement. Checkpoints saved every 10 epochs.

---

### Stage: eval

Evaluates a trained model on the test split and prints mAP50 / mAP50-95.

```bash
uv run tool-train --stage eval
```

Automatically uses the most recently modified `best.pt` in `runs/`. Pass `--model` to specify explicitly (not yet wired as a CLI flag — edit the script or call `evaluate()` directly if needed).

---

### Stage: finetune

Fine-tunes the latest synthetic-trained model on real annotated images. Skipped automatically if `data/real/images/` is empty.

```bash
uv run tool-train --stage finetune
```

**Input:** latest `runs/detect/*/weights/best.pt` + `data/dataset/data.yaml`

**Output:** `runs/detect/finetune*/weights/best.pt`

Configured in `config.yaml`:

```yaml
training:
  fine_tune_epochs: 30
  fine_tune_lr: 0.001
```

Early stopping: 5 epochs patience.

---

## Real Data

Place real annotated images in:

```
data/real/images/   ← .jpg / .jpeg / .png
data/real/labels/   ← YOLO-format .txt (one per image)
```

YOLO label format — one line per object:

```
<class_idx> <cx> <cy> <width> <height>
```

All values normalized 0–1. `class_idx` must match the class order in `config.yaml`.

The `prep` stage merges real images into the dataset before splitting. Fine-tuning additionally runs a second training pass focused on real images.

---

## Outputs

| Path | Contents |
|------|----------|
| `runs/detect/synthetic*/weights/best.pt` | Best synthetic-trained weights |
| `runs/detect/synthetic*/weights/last.pt` | Last checkpoint |
| `runs/detect/finetune*/weights/best.pt` | Best fine-tuned weights (if real data present) |
| `runs/detect/synthetic*/` | Training curves, confusion matrix, val predictions |

---

## Configuration Reference

All training parameters live in `config.yaml`:

```yaml
training:
  model: yolov8m.pt          # YOLOv8 variant (n/s/m/l/x); larger = slower but more accurate
  epochs: 100                # max training epochs
  batch_size: 16             # reduce if GPU OOM
  imgsz: 640                 # input resolution (must match render resolution)
  fine_tune_epochs: 30       # epochs for real-data fine-tuning pass
  fine_tune_lr: 0.001        # learning rate for fine-tuning
```

## Class Ordering

Class indices in label files are determined by the order of classes in `config.yaml`. **Do not reorder classes after generating label files** — this will silently misalign labels. If you need to add or reorder classes, regenerate data from the render step.
