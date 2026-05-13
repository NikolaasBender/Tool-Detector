# Tool Detector

YOLOv8 object detection for handheld workshop tools — bike shop, car mechanic, wood shop, maker space. Built to feed a UR5 robot arm with tool identity and bounding-box location so it can pick things up.

**[Model on Hugging Face](https://huggingface.co/x-not/tool-detector)**

---

## Quick Start (just run inference)

```bash
git clone https://github.com/NikolaasBender/Tool-Detector
cd Tool-Detector
uv sync

# Download trained weights
mkdir -p models
huggingface-cli download x-not/tool-detector best.pt --local-dir models/

# Open the inference viewer (edit MODEL_PATH in viewer.py to point at models/best.pt)
uv run python viewer.py          # → http://localhost:8080
```

Drop test images in `data/true_test_images/` and hit **Run** in the browser.

---

## Full Pipeline (train your own)

### Prerequisites

- Python 3.12, [uv](https://docs.astral.sh/uv/) (`pip install uv`)
- CUDA GPU (rendering + training both require it)
- [Git LFS](https://git-lfs.com/) for committing `.pt` weights

```bash
uv sync
```

### 1 — Get tool meshes

Provide CAD files (`.stl`, `.obj`, `.step`) or reference photos.

```bash
# From CAD files
uv run organize-cad --mapping-file cad_mappings.yaml

# From reference photos (requires TripoSR — clone it first)
git clone https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR
uv run mesh-prep
```

Output: `meshes/{class_slug}/model.obj`

### 2 — Add background photos (optional)

Drop any workshop/workbench photos into `backgrounds/photos/`. Without them the pipeline uses procedural gradient backgrounds.

### 3 — Render synthetic training data

```bash
uv run blenderproc run scripts/render.py
# or per-class: --classes hex_key_set,cassette_lockring_tool
# or phases:    --phase sprites / --phase composite / --phase all (default)
```

Output: `data/synthetic/images/` + `data/synthetic/coco_annotations.json`

### 4 — Train

```bash
uv run tool-train --stage all      # prep → train → eval → finetune → eval
```

Stages can be run individually (`prep`, `train`, `eval`, `finetune`).
Weights land in `runs/detect/synthetic*/weights/best.pt`.
Copy the final model to `models/best.pt` before committing/uploading.

### 5 — Annotate and fine-tune on real images (optional)

See [docs/label_studio.md](docs/label_studio.md) for the Label Studio annotation workflow.

```bash
# Convert LS export → YOLO labels
uv run ls-to-yolo \
  --export data/real_tool_data/export/project.json \
  --images-root data/real_tool_data \
  --config config_real.yaml \
  --out-dir data/real

# Re-run prep + finetune
uv run tool-train --stage prep
uv run tool-train --stage finetune
```

---

## Label Studio ML Backend

Serve the model as a pre-annotation backend for Label Studio:

```bash
MODEL_PATH=models/best.pt \
  CONF_THRESHOLD=0.3 \
  LS_LOCAL_FILES_ROOT=/path/to/label-studio-data \
  uv run tool-ls-backend
```

Add the backend in Label Studio → Project → Settings → Model:
- Linux Docker Engine: `http://172.17.0.1:9090`
- Docker Desktop / Mac / Windows: `http://host.docker.internal:9090`

Supports both trained YOLOv8 checkpoints and YOLO-World open-vocab checkpoints.
See env vars at the top of [`scripts/ls_backend.py`](scripts/ls_backend.py).

---

## Classes

Current trained model (`config_real.yaml`, 6 classes):

| Class | Slug |
|-------|------|
| Allen Key Set | `allen_key_set` |
| Allen Key | `allen_key` |
| Screwdriver | `screw_driver` |
| Hammer | `hammer` |
| Cutters | `cutters` |
| Pliers | `pliers` |

Full target list (45+ classes for synthetic pipeline): [docs/tool_list.md](docs/tool_list.md)

---

## Docs

- [docs/data_generation.md](docs/data_generation.md) — synthetic rendering pipeline
- [docs/training.md](docs/training.md) — training stages and configuration
- [docs/label_studio.md](docs/label_studio.md) — annotation workflow and LS backend
- [docs/tool_list.md](docs/tool_list.md) — full target class list by environment
