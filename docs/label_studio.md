# Label Studio Annotation Workflow

## Setup

Run Label Studio with local file access:

```bash
docker run -it -p 8080:8080 \
  -v $(pwd)/data/real_tool_data:/label-studio/data \
  -e LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
  -e LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/label-studio/data \
  heartexlabs/label-studio:latest
```

Create a project and import images from local storage (Settings → Cloud Storage → Local files).

Use a `RectangleLabels` labeling config. Label names must match the class `name` fields in `config_real.yaml`.

## Export and Convert

1. Label Studio → Export → JSON format
2. Convert to YOLO:

```bash
uv run ls-to-yolo \
  --export data/real_tool_data/export/project-N-at-....json \
  --images-root data/real_tool_data \
  --config config_real.yaml \
  --out-dir data/real
```

Output goes to `data/real/images/` and `data/real/labels/`.

## Retrain

```bash
uv run tool-train --stage prep       # merge real + synthetic, resplit
uv run tool-train --stage finetune   # fine-tune latest synthetic run
```

## ML Backend (pre-annotation)

Serve the trained model as a pre-annotation server:

```bash
MODEL_PATH=models/best.pt \
  CONF_THRESHOLD=0.3 \
  LS_LOCAL_FILES_ROOT=$(pwd)/data/real_tool_data \
  uv run tool-ls-backend
```

Add in Label Studio → Project → Settings → Model:
- Linux Docker Engine: `http://172.17.0.1:9090`
- Docker Desktop: `http://host.docker.internal:9090`

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `yolov8x-worldv2.pt` | Path to `.pt` weights |
| `CONF_THRESHOLD` | `0.05` | Detection confidence cutoff |
| `LS_URL` | `http://localhost:8080` | Label Studio base URL |
| `LS_API_KEY` | — | Label Studio API token |
| `LS_LOCAL_FILES_ROOT` | — | Host path mapped to LS local files root |
| `LS_CLASSES` | 6 workshop tools | Classes for YOLO-World mode (comma-separated) |
| `PORT` | `9090` | Backend port |

The backend auto-detects whether the model is a standard trained checkpoint or a YOLO-World open-vocab checkpoint and switches modes accordingly.
