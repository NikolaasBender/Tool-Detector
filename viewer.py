"""
Tool Detector Viewer — NiceGUI app for running inference on test images.
Run with: uv run python viewer.py
"""

from pathlib import Path
import base64
import io

from nicegui import ui
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

MODEL_PATH = Path("runs/detect/runs/synthetic2/weights/best.pt")
IMAGES_DIR = Path("data/true_test_images")

CLASS_COLORS = {
    "hex_key_set": "#22c55e",
    "cassette_lockring_tool": "#f97316",
}
DEFAULT_COLOR = "#3b82f6"


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))


model: YOLO | None = None


def load_model() -> None:
    global model
    model = YOLO(str(MODEL_PATH))


def run_inference(img_path: Path, conf: float) -> tuple[Image.Image, list[dict]]:
    assert model is not None
    results = model(img_path, conf=conf, verbose=False)[0]
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Scale font to image size so labels are readable regardless of resolution
    font_size = max(12, img.width // 60)
    font = ImageFont.load_default(size=font_size)
    pad = 6

    detections = []

    for box in results.boxes:
        cls_id = int(box.cls)
        name = model.names[cls_id]
        conf_val = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = CLASS_COLORS.get(name, DEFAULT_COLOR)
        rgb = hex_to_rgb(color)

        # Box
        draw.rectangle([x1, y1, x2, y2], outline=rgb, width=max(3, img.width // 300))

        # Label background + text
        label = f" {name}  {conf_val:.0%} "
        bbox = font.getbbox(label)
        lw, lh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ly = max(y1 - lh - pad * 2, 0)
        draw.rectangle([x1, ly, x1 + lw + pad * 2, ly + lh + pad * 2], fill=rgb)
        draw.text((x1 + pad, ly + pad), label.strip(), font=font, fill="white")

        detections.append({"name": name, "conf": conf_val, "box": (x1, y1, x2, y2)})

    return img, detections


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@ui.page("/")
def index():
    ui.add_head_html("""
    <style>
        body { background-color: #0f1117; }
        .sidebar-btn .q-btn__content { justify-content: flex-start; }
        .sidebar-btn { border-radius: 8px !important; }
        .sidebar-btn:hover { background: rgba(99,102,241,0.15) !important; }
        .selected-img-btn { background: rgba(99,102,241,0.25) !important; border-left: 3px solid #6366f1 !important; }
        .q-slider__track-container { height: 6px !important; }
        .q-slider__track { border-radius: 3px !important; }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #374151; border-radius: 2px; }
    </style>
    """)

    images = sorted(IMAGES_DIR.glob("*.jpg"))
    state = {"image_path": images[0] if images else None, "conf": 0.25}
    image_buttons: dict[Path, ui.button] = {}

    def refresh():
        if model is None:
            status_label.set_text("Loading model...")
            return
        if state["image_path"] is None:
            return

        img, dets = run_inference(state["image_path"], state["conf"])
        image_el.set_source(pil_to_base64(img))

        # Top badge row
        detections_row.clear()
        with detections_row:
            if dets:
                for d in dets:
                    color = CLASS_COLORS.get(d["name"], DEFAULT_COLOR)
                    ui.element("span").classes("px-3 py-1 rounded-full text-xs font-semibold tracking-wide").style(
                        f"background-color:{color}22; color:{color}; border:1px solid {color}66;"
                    ).text = f"{d['name']}  {d['conf']:.0%}"
            else:
                ui.label("No detections").classes("text-gray-500 italic text-sm")

        # Detections table
        detections_list.clear()
        with detections_list:
            with ui.row().classes("items-center gap-2 mb-3"):
                ui.icon("list_alt").style("color:#6366f1; font-size:1.1rem;")
                ui.label("Detections").style("color:#9ca3af; font-size:0.8rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase;")
                count = len(dets)
                ui.badge(str(count)).props("rounded").style(
                    "background:#6366f133; color:#818cf8; font-size:0.75rem;"
                )

            if dets:
                for i, d in enumerate(dets):
                    color = CLASS_COLORS.get(d["name"], DEFAULT_COLOR)
                    x1, y1, x2, y2 = d["box"]
                    with ui.row().classes("items-center gap-3 py-2 w-full").style(
                        f"border-bottom: 1px solid #1f2937;" if i < len(dets) - 1 else ""
                    ):
                        # Colour dot
                        ui.element("div").style(
                            f"width:10px; height:10px; border-radius:50%; background:{color}; flex-shrink:0;"
                        )
                        # Class name
                        ui.label(d["name"]).style(
                            "color:#e5e7eb; font-size:0.9rem; font-weight:600; flex:1;"
                        )
                        # Box coords
                        ui.label(f"({x1}, {y1}) → ({x2}, {y2})").style(
                            "color:#4b5563; font-size:0.75rem; font-family:monospace;"
                        )
                        # Confidence bar
                        with ui.element("div").style("width:80px; position:relative;"):
                            ui.element("div").style(
                                "height:6px; background:#1f2937; border-radius:3px; width:100%;"
                            )
                            ui.element("div").style(
                                f"height:6px; background:{color}; border-radius:3px; width:{d['conf']*100:.0f}%;"
                                " position:absolute; top:0; left:0;"
                            )
                        ui.label(f"{d['conf']:.0%}").style(
                            f"color:{color}; font-size:0.85rem; font-weight:700; font-family:monospace; width:36px; text-align:right;"
                        )
            else:
                ui.label("No detections at this threshold — try lowering confidence").style(
                    "color:#4b5563; font-size:0.85rem; font-style:italic;"
                )

        count = len(dets)
        status_label.set_text(
            f"{state['image_path'].name}  ·  {count} detection{'s' if count != 1 else ''}  ·  conf ≥ {state['conf']:.2f}"
        )

    def select_image(path: Path):
        for btn in image_buttons.values():
            btn.classes(remove="selected-img-btn")
        image_buttons[path].classes(add="selected-img-btn")
        state["image_path"] = path
        refresh()

    with ui.row().classes("w-full h-screen gap-0"):

        # ── Sidebar ──────────────────────────────────────────────────────────
        with ui.column().classes("flex-shrink-0 h-full p-4 gap-1 overflow-y-auto").style(
            "width:220px; background:#161b27; border-right:1px solid #1f2937;"
        ):
            with ui.row().classes("items-center gap-2 mb-4 px-1"):
                ui.icon("image_search").style("color:#6366f1; font-size:1.4rem;")
                ui.label("Test Images").style("color:#e5e7eb; font-weight:700; font-size:0.95rem; letter-spacing:0.05em;")

            for img_path in images:
                btn = (
                    ui.button(img_path.name, on_click=lambda e, p=img_path: select_image(p))
                    .classes("w-full text-xs font-mono normal-case sidebar-btn")
                    .props("flat align=left no-caps")
                    .style("color:#9ca3af; padding:8px 10px;")
                )
                image_buttons[img_path] = btn

        # ── Main area ────────────────────────────────────────────────────────
        with ui.column().classes("flex-1 h-full min-w-0 p-6 gap-4").style("background:#0f1117;"):

            # Header
            with ui.row().classes("items-center gap-3"):
                ui.icon("radar").style("color:#6366f1; font-size:2rem;")
                with ui.column().classes("gap-0"):
                    ui.label("Tool Detector").style("color:#f9fafb; font-size:1.5rem; font-weight:800; letter-spacing:-0.02em;")
                    ui.label("YOLOv8 · synthetic2").style("color:#6b7280; font-size:0.75rem;")

            # Image panel
            with ui.element("div").classes("w-full rounded-xl overflow-hidden").style(
                "background:#161b27; border:1px solid #1f2937;"
            ):
                image_el = ui.image().classes("w-full object-contain").style(
                    "max-height:62vh; display:block;"
                )

            # Detection badges
            detections_row = ui.row().classes("flex-wrap gap-2 min-h-8 items-center")

            # Status bar
            status_label = ui.label("").style("color:#4b5563; font-size:0.78rem; font-family:monospace;")

            # Confidence slider
            with ui.row().classes("items-center gap-4 w-full pt-1").style(
                "background:#161b27; border:1px solid #1f2937; border-radius:12px; padding:14px 20px;"
            ):
                ui.icon("tune").style("color:#6366f1;")
                ui.label("Confidence").style("color:#9ca3af; font-size:0.85rem; font-weight:600; width:90px;")

                def on_slider_change(e):
                    state["conf"] = round(e.value, 2)
                    conf_label.set_text(f"{state['conf']:.0%}")
                    if state["image_path"]:
                        refresh()

                ui.slider(
                    min=0.05, max=0.95, step=0.01,
                    value=state["conf"],
                    on_change=on_slider_change,
                ).classes("flex-1").props("color=indigo thumb-size=16px track-size=6px")

                conf_label = ui.label(f"{state['conf']:.0%}").style(
                    "color:#6366f1; font-weight:700; font-size:1rem; font-family:monospace; width:44px; text-align:right;"
                )

            # Detections list
            detections_list = ui.element("div").classes("w-full").style(
                "background:#161b27; border:1px solid #1f2937; border-radius:12px; padding:16px 20px; min-height:60px;"
            )

    def startup():
        status_label.set_text("Loading model...")
        load_model()
        if images:
            select_image(images[0])

    ui.timer(0.1, startup, once=True)


ui.run(title="Tool Detector", port=8080, reload=False, dark=True)
