# Inference

WorldGround3D answers any number of queries on one image. The image prefix of the backbone is computed once and reused across queries, so adding prompts is cheap.

## Setup

Install a CUDA build of PyTorch first, then:

```bash
pip install -r inference/requirements.txt
```

`flash-linear-attention`, `causal-conv1d`, and `flash-attn` are optional; without them the model falls back to the Transformers and SDPA paths.

The default model is [`VCLab-PolyU/WorldGround3D-2B`](https://huggingface.co/VCLab-PolyU/WorldGround3D-2B), downloaded on first use. `--model` also accepts a local directory, including checkpoints exported with `python tools/evaluate_worldground3d.py --export-only`.

## Command line

```bash
python inference/infer_worldground3d.py --image image.jpg \
  --category chair \
  --referring 'the chair next to the table' \
  --intrinsics intrinsics.json \
  --output predictions.json --vis predictions.png
```

| Flag | Meaning |
|:--|:--|
| `--category TEXT` | All instances of a category. Repeatable |
| `--referring TEXT` | A free-form query: appearance, spatial relations, intent, composition. Repeatable |
| `--visual-prompts FILE` | A JSON list of points and boxes, or an object with `"units": "pixel"` and a `prompts` list. Coordinates are 0–1000 normalized by default. Repeatable |
| `--intrinsics K` | A JSON file with a `"K"` entry, or nine comma-separated values. When omitted, the built-in camera head estimates K |
| `--score-threshold` | Targetness threshold, `0.35` by default. Queries can return zero, one, or many objects |
| `--surface-grid N` | Also decode an N×N grid of surface points per detection |
| `--vis FILE` | Draw the projected 3D boxes (and surface points) on the image |
| `--no-prefix-cache` | Run every query through the full backbone, the reference path for checking cache reuse |

The same CLI is available as `tools/infer_worldground3d.py`. To compare cached and independent queries, run `python inference/check_prefix_cache.py --model /path/to/model --image image.jpg`.

A visual-prompt file looks like this; each prompt is lifted to exactly one 3D box, in order:

```json
{"units": "pixel", "prompts": [
  {"type": "point", "coordinates": [812, 455]},
  {"type": "bbox", "coordinates": [120, 300, 410, 690]}
]}
```

## Python API

```python
from worldground3d import WorldGround3DPredictor

predictor = WorldGround3DPredictor.from_pretrained("VCLab-PolyU/WorldGround3D-2B")
context = predictor.encode_image("image.jpg", intrinsics=None)   # K is estimated when None

results = predictor.predict(context, [
    "chair",
    {"referring": "something I can sit on while working at the desk"},
    {"visual_prompts": [{"type": "point", "coordinates": [520, 610]}], "units": "norm1000"},
], surface_grid=0)
```

`detect(context, categories)`, `ground(context, expression)`, and `visual_prompt(context, prompts)` are shortcuts for the three prompt types.

## Output

Each query returns a list of detections in the OpenCV camera frame (X right, Y down, Z forward, meters):

| Field | Meaning |
|:--|:--|
| `score` | Targetness score |
| `box2d_xyxy` | 2D box in source-image pixels |
| `center_cam` | 3D box center |
| `dimensions_lwh` | Length, width, height along the object-local X, Y, Z axes |
| `rotation_cam` | 3×3 rotation from object-local to camera axes; `rotation_rpy` gives the same rotation as roll, pitch, yaw |
| `corners_cam` | The eight cuboid corners |
| `surface_points_cam`, `surface_pixels_xy`, `surface_in_box` | Only with `surface_grid > 0`: metric surface points, their source pixels, and whether each lies inside the predicted cuboid |

The axis convention is specified in the [geometry contract](LOCAL_BOX_AXES.md).
