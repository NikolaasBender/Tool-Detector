# Synthetic Data Generation

Training data is generated via a 2D compositing pipeline: tool meshes are rendered as RGBA sprites (transparent background) in Blender, then composited onto random background photos with randomised scale, position, and flip. Bounding box annotations are exact (no 3D projection approximation).

## Pipeline Overview

```
meshes/{class}/model.obj
        │
        ▼
[Phase 1] BlenderProc renders RGBA sprites
        │   • Random tool rotation (all axes)
        │   • Random camera angle (10–85° elevation, full azimuth)
        │   • Random camera distance (0.6–2.5m)
        │   • Random area light (colour temperature + intensity)
        │   • Transparent background via Cycles film transparency
        │   • GPU accelerated (OptiX on RTX cards)
        ▼
data/sprites/{class}/000.png … 049.png   ← RGBA PNGs
        │
        ▼
[Phase 2] PIL compositing (no Blender needed)
        │   • Random background photo (or procedural gradient fallback)
        │   • Random scale: tool occupies 15–65% of image width
        │   • Random position within frame
        │   • Random horizontal flip
        │   • Exact bbox recorded from paste coordinates
        ▼
data/synthetic/images/*.jpg + coco_annotations.json
```

## Prerequisites

- At least one tool mesh per class in `meshes/{class_slug}/model.obj`
- (Optional) Real background photos in `backgrounds/photos/` — any `.jpg`/`.png`/`.webp` files work. Workshop/bench photos give the most realistic composites. Without them the pipeline falls back to procedural gradient backgrounds.

See [docs/tool_list.md](tool_list.md) for class slugs and how to obtain meshes.

## Commands

### Render sprites only

Renders RGBA transparent-background PNGs into `data/sprites/`. Fast to iterate on — reuse sprites for multiple composite runs without re-rendering.

```bash
uv run blenderproc run scripts/render.py --phase sprites
uv run blenderproc run scripts/render.py --phase sprites --classes hex_key_set,cassette_lockring_tool
```

### Composite only

Reads existing sprites from `data/sprites/` and composites them onto backgrounds. Pure PIL — no Blender, runs quickly.

```bash
uv run blenderproc run scripts/render.py --phase composite
uv run blenderproc run scripts/render.py --phase composite --classes hex_key_set
```

### Full pipeline (sprites + composite)

```bash
uv run blenderproc run scripts/render.py
uv run blenderproc run scripts/render.py --classes hex_key_set,cassette_lockring_tool
```

## Output

| Path | Contents |
|------|----------|
| `data/sprites/{class}/` | RGBA PNGs (transparent BG), one per Blender render |
| `data/synthetic/images/` | Composited JPEG training images |
| `data/synthetic/coco_annotations.json` | COCO-format annotations |

## Configuration

All render parameters live in `config.yaml` under the `render:` key:

```yaml
render:
  images_per_class: 200        # composited images to generate per class
  sprites_per_class: 50        # RGBA sprites rendered per class (reused across composites)
  resolution: [640, 640]
  camera_distance_range: [0.6, 2.5]
  light_intensity_range: [100, 500]
  composite_scale_range: [0.15, 0.65]  # tool width as fraction of image width
```

## Background Photos

Drop any workshop/workbench photos into `backgrounds/photos/`. More variety = better sim-to-real transfer. Even 10–20 photos provide good coverage across 200 composites per class.

Recommended sources: [Unsplash](https://unsplash.com), [Pexels](https://www.pexels.com) (search "workbench", "workshop", "tool bench").
