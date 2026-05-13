#!/usr/bin/env python3
"""
Label Studio ML backend for YOLOv8 tool detection.

Run:
    uv run tool-ls-backend

Required env vars:
    LS_URL       Label Studio base URL, e.g. http://localhost:8080
    LS_API_KEY   Token from Label Studio → Account → Access Token

Optional env vars:
    MODEL_PATH          path to YOLO-World .pt weights (default: yolov8s-worldv2.pt, auto-downloaded)
    LS_CLASSES          comma-separated class names matching your LS labeling config labels
                        (default: "allen key set,screw driver,allen key,hammer,pliers,cutters")
    FROM_NAME           RectangleLabels name attr in your labeling config (default: label)
    TO_NAME             Image name attr in your labeling config (default: image)
    CONF_THRESHOLD      detection confidence cutoff (default: 0.25)
    PORT                server port (default: 9090)
    LS_LOCAL_FILES_ROOT host path that maps to Label Studio's LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT
                        When set, local-files URLs are read directly from disk (no HTTP auth needed).
                        e.g. if LS container has -v /home/nick/data:/label-studio/data/local-files
                        and LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/label-studio/data/local-files,
                        set LS_LOCAL_FILES_ROOT=/home/nick/data

Label Studio ML backend URL (add in Project → Settings → Model):
    - Docker Desktop / Mac / Windows: http://host.docker.internal:9090
    - Linux Docker Engine:            http://172.17.0.1:9090
      (or run: ip route | awk '/default/{print $3}' to find bridge IP)
"""

import io
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel
from ultralytics import YOLO, YOLOWorld

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "yolov8x-worldv2.pt")
LS_CLASSES = [c.strip() for c in os.getenv("LS_CLASSES", "allen key set,screw driver,allen key,hammer,pliers,cutters").split(",") if c.strip()]
LS_URL = os.getenv("LS_URL", "http://localhost:8080").rstrip("/")
LS_API_KEY = os.getenv("LS_API_KEY", "")
FROM_NAME = os.getenv("FROM_NAME", "label")
TO_NAME = os.getenv("TO_NAME", "image")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.05"))
PORT = int(os.getenv("PORT", "9090"))
LS_LOCAL_FILES_ROOT = os.getenv("LS_LOCAL_FILES_ROOT", "").rstrip("/")
MODEL_VERSION = "v1"

# ── Model ──────────────────────────────────────────────────────────────────────
_model: YOLO | None = None
_active_classes: list[str] = []


def get_model() -> YOLO:
    global _model, _active_classes
    if _model is None:
        logger.info(f"Loading model: {MODEL_PATH}")
        _model = YOLO(MODEL_PATH)
        if hasattr(_model.model, "set_classes"):
            # YOLO-World checkpoint: use text-prompted open-vocabulary detection
            _model.model.set_classes(LS_CLASSES)
            _active_classes = LS_CLASSES
            logger.info(f"YOLO-World mode — active classes: {_active_classes}")
        else:
            # Standard trained checkpoint: use baked-in class names
            _active_classes = list(_model.names.values())
            logger.info(f"Standard YOLO mode — model classes: {_active_classes}")
    return _model


# ── Image fetching ─────────────────────────────────────────────────────────────
def _parse_local_files_path(url: str) -> Path | None:
    """Extract the ?d= path from a local-files URL and resolve it on the host filesystem."""
    if "/data/local-files/" not in url or not LS_LOCAL_FILES_ROOT:
        return None
    from urllib.parse import parse_qs, urlparse
    qs = parse_qs(urlparse(url if url.startswith("http") else "http://x" + url).query)
    d = qs.get("d", [None])[0]
    if not d:
        return None
    return Path(LS_LOCAL_FILES_ROOT) / d


def fetch_image(url: str) -> Image.Image:
    logger.info(f"fetch_image url: {url!r}")
    # Fast path: read local-files directly from disk, no HTTP round-trip or auth needed
    local_path = _parse_local_files_path(url)
    if local_path is not None:
        logger.info(f"fetch_image local_path: {local_path} exists={local_path.exists()}")
        if local_path.exists():
            img = Image.open(local_path).convert("RGB")
            logger.info(f"fetch_image loaded local file size={img.size}")
            return img
        logger.warning(f"Local file not found at {local_path}, falling back to HTTP")

    if url.startswith("/"):
        url = LS_URL + url
    headers = {"Authorization": f"Token {LS_API_KEY}"} if LS_API_KEY else {}
    resp = httpx.get(url, headers=headers, timeout=30, follow_redirects=True)
    resp.raise_for_status()
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    logger.info(f"fetch_image loaded via HTTP size={img.size}")
    return img


# ── Prediction helpers ─────────────────────────────────────────────────────────
def box_to_ls(x1: float, y1: float, x2: float, y2: float,
              label: str, score: float, img_w: int, img_h: int) -> dict:
    return {
        "id": uuid.uuid4().hex[:8],
        "type": "rectanglelabels",
        "from_name": FROM_NAME,
        "to_name": TO_NAME,
        "original_width": img_w,
        "original_height": img_h,
        "image_rotation": 0,
        "value": {
            "rotation": 0,
            "x": x1 / img_w * 100,
            "y": y1 / img_h * 100,
            "width": (x2 - x1) / img_w * 100,
            "height": (y2 - y1) / img_h * 100,
            "rectanglelabels": [label],
        },
        "score": score,
    }


# ── App ────────────────────────────────────────────────────────────────────────
def _check_ls_token() -> None:
    logger.info(f"LS_URL:              {LS_URL}")
    logger.info(f"LS_API_KEY:          {'SET (len=%d)' % len(LS_API_KEY) if LS_API_KEY else 'NOT SET — image fetch will 401'}")
    logger.info(f"LS_LOCAL_FILES_ROOT: {'SET → ' + LS_LOCAL_FILES_ROOT if LS_LOCAL_FILES_ROOT else 'not set (HTTP fetch only)'}")
    logger.info(f"CONF_THRESHOLD:      {CONF_THRESHOLD}")
    logger.info(f"LS_CLASSES:          {LS_CLASSES}")

    if not LS_API_KEY:
        logger.warning("LS_API_KEY is not set — HTTP image fetches will fail with 401")
        return

    try:
        resp = httpx.get(
            f"{LS_URL}/api/current-user/",
            headers={"Authorization": f"Token {LS_API_KEY}"},
            timeout=5,
        )
        if resp.status_code == 200:
            username = resp.json().get("username", "?")
            logger.info(f"Label Studio auth OK — logged in as '{username}'")
        elif resp.status_code == 401:
            logger.error("Label Studio auth FAILED — token is invalid or expired; image fetches will 401")
        else:
            logger.warning(f"Label Studio auth check returned {resp.status_code} — check LS_URL")
    except httpx.ConnectError:
        logger.warning(f"Could not reach Label Studio at {LS_URL} — is it running?")
    except Exception as e:
        logger.warning(f"Auth check failed: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _check_ls_token()
    get_model()
    yield


app = FastAPI(title="Tool Detector ML Backend", lifespan=lifespan)


class PredictRequest(BaseModel):
    tasks: list[dict[str, Any]]
    model_version: str | None = None
    project: str | None = None
    label_config: str | None = None
    params: dict[str, Any] | None = None


@app.get("/health")
def health():
    return {"status": "UP", "model_class": "YOLOv8ToolDetector", "model_version": MODEL_VERSION}


@app.get("/")
def root():
    return {"status": "UP"}


@app.post("/setup")
def setup(request: dict = {}):
    return {"model_version": MODEL_VERSION}


@app.post("/webhook")
def webhook(request: dict = {}):
    action = request.get("action", "unknown")
    logger.info(f"Webhook: {action}")
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest):
    m = get_model()
    results = []

    for task in request.tasks:
        img_url = task.get("data", {}).get("image")
        if not img_url:
            results.append({"result": [], "score": 0.0, "model_version": MODEL_VERSION})
            continue

        try:
            img = fetch_image(img_url)
            img_w, img_h = img.size
            # Run at conf=0.01 to see raw scores, then filter to CONF_THRESHOLD
            yolo_out = m(np.array(img), conf=0.01, verbose=False)[0]

            all_boxes = [(float(b.conf), _active_classes[int(b.cls)]) for b in yolo_out.boxes]
            if all_boxes:
                logger.info(f"Task {task.get('id')} raw hits: " +
                            ", ".join(f"{lbl}={sc:.2f}" for sc, lbl in sorted(all_boxes, reverse=True)))
            else:
                logger.info(f"Task {task.get('id')}: no raw detections at conf=0.01")

            boxes = []
            scores = []
            for box in yolo_out.boxes:
                score = float(box.conf)
                if score < CONF_THRESHOLD:
                    continue
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                label = _active_classes[int(box.cls)]
                boxes.append(box_to_ls(x1, y1, x2, y2, label, score, img_w, img_h))
                scores.append(score)

            logger.info(f"Task {task.get('id')}: {len(boxes)} detection(s) at conf≥{CONF_THRESHOLD}")
            results.append({
                "result": boxes,
                "score": float(np.mean(scores)) if scores else 0.0,
                "model_version": MODEL_VERSION,
            })

        except Exception as e:
            logger.error(f"Task {task.get('id')} failed: {e}", exc_info=True)
            results.append({"result": [], "score": 0.0, "model_version": MODEL_VERSION})

    return {"results": results}


def main():
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")


if __name__ == "__main__":
    main()
