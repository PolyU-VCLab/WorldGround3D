#!/usr/bin/env python3
"""Run WorldGround3D category, referring and visual queries on one image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image
import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from worldground3d.data.inputs import (  # noqa: E402
    WorldGround3DSample,
    prepare_qwen35_processor_inputs,
    validate_qwen35_image_grid_matches_raster,
)
from worldground3d import WorldGround3DPredictor, draw_detections  # noqa: E402
from worldground3d.data.prompts import format_category_prompt, prepare_visual_prompts  # noqa: E402
from worldground3d.predictor import DEFAULT_MODEL_ID  # noqa: E402
from worldground3d.data.transforms import (  # noqa: E402
    WORLDGROUND3D_MAX_PIXELS,
    WORLDGROUND3D_MIN_PIXELS,
    ResizeCropPadTransform,
    worldground3d_resize_crop_pad_rgb_and_intrinsics,
)

DEFAULT_MODEL = (
    str(REPOSITORY_ROOT) if (REPOSITORY_ROOT / "worldground3d_config.json").is_file() else DEFAULT_MODEL_ID
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", "--sidecar", dest="model", default=DEFAULT_MODEL, help="Local model directory or Hub repo id.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--intrinsics", default=None,
                        help="JSON file with 'K', or nine comma-separated row-major values. "
                             "Omit to use the predicted camera.")
    parser.add_argument("--category", action="append", default=[], help="Repeatable category query.")
    parser.add_argument("--referring", action="append", default=[], help="Repeatable free-form query.")
    parser.add_argument("--visual-prompts", action="append", default=[],
                        help="JSON file: a list of {'type': 'point'|'bbox', 'coordinates': [...]} in 0-1000 "
                             "units, or {'units': 'pixel', 'prompts': [...]}. Repeatable.")
    parser.add_argument("--score-threshold", type=float, default=0.35)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16, help="Queries decoded per backbone suffix batch.")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"),
                        default="bfloat16" if torch.cuda.is_available() else "float32")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-prefix-cache", action="store_true",
                        help="Run every query through the full backbone (reference path).")
    parser.add_argument("--surface-grid", type=int, default=0,
                        help="Decode N x N visible-surface points per detection (0 disables).")
    parser.add_argument("--output", default="-", help="JSON output path, or '-' for stdout.")
    parser.add_argument("--vis", default=None, help="Optional path for a projected-3D-box overlay.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-id", help="Attach the evaluator image ID to the output.")
    parser.add_argument("--sub-dataset", help="Attach the evaluator subset to the output.")
    parser.add_argument("--category-present", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--pretty", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--min-pixels", type=int, default=WORLDGROUND3D_MIN_PIXELS, help=argparse.SUPPRESS)
    parser.add_argument("--max-pixels", type=int, default=WORLDGROUND3D_MAX_PIXELS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 < args.min_pixels <= args.max_pixels:
        parser.error("pixel budgets must be positive and ordered")
    return args


def main() -> None:
    args = parse_args()
    queries: list[dict] = [{"category": text} for text in args.category]
    queries += [{"referring": text} for text in args.referring]
    for path in args.visual_prompts:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(spec, list):
            spec = {"prompts": spec}
        queries.append({"visual_prompts": spec["prompts"], "units": spec.get("units", "norm1000"),
                        "label": spec.get("label", Path(path).stem)})
    if not queries:
        raise SystemExit("provide at least one --category, --referring, or --visual-prompts")

    intrinsics = args.intrinsics
    if intrinsics is not None and not Path(intrinsics).exists():
        intrinsics = [float(value) for value in intrinsics.split(",")]

    torch.manual_seed(args.seed)
    predictor = WorldGround3DPredictor.from_pretrained(
        args.model, device=args.device, dtype=getattr(torch, args.dtype)
    )
    context = predictor.encode_image(args.image, intrinsics=intrinsics)
    results = predictor.predict(
        context,
        queries,
        score_threshold=args.score_threshold,
        top_k=args.top_k,
        batch_size=args.batch_size,
        use_prefix_cache=not args.no_prefix_cache,
        surface_grid=args.surface_grid,
    )
    payload = {"image": str(args.image), "image_size_wh": list(context.source_size_wh), "results": results}
    for key in ("image_id", "sub_dataset", "category_present"):
        value = getattr(args, key)
        if value is not None:
            payload[key] = value
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if args.output == "-":
        sys.stdout.write(text)
    else:
        Path(args.output).write_text(text, encoding="utf-8")
    if args.vis:
        with Image.open(args.image) as image:
            draw_detections(image, results).save(args.vis)


def prepare_inference_sample(
    *,
    processor: Any,
    image: Image.Image,
    category: str,
    intrinsics: torch.Tensor,
    min_pixels: int = WORLDGROUND3D_MIN_PIXELS,
    max_pixels: int = WORLDGROUND3D_MAX_PIXELS,
    resize_shape: tuple[int, int] | None = None,
    resize_scale: float = 1.0,
    augmentation_policy: str = "full_frame",
    pixel_budget: int = 1024 * 1024,
    aspect_ratio_min: float = 0.5,
    aspect_ratio_max: float = 2.0,
    visual_prompts: list[dict[str, Any]] | None = None,
    referring_expression: str | None = None,
) -> WorldGround3DSample:
    """Resize the complete RGB raster and K without any evaluation cropping."""

    # Evaluation always retains the complete source raster. Training augmentations
    # must not silently crop targets or prompts at this boundary.
    if resize_shape is not None or resize_scale != 1.0:
        raise ValueError("Inference requires full-frame resize; crop/canvas overrides are unsupported")
    if augmentation_policy != "full_frame" or pixel_budget != 1024 * 1024:
        raise ValueError("Inference requires 1024x1024 full_frame letterbox")
    image, resized_intrinsics, transform = worldground3d_resize_crop_pad_rgb_and_intrinsics(
        image, intrinsics, output_size_wh=(1024,1024), resize_scale=1.0)
    output_width, output_height = image.size
    prompt_text = referring_expression if referring_expression is not None else format_category_prompt(category)
    if visual_prompts is not None:
        prompt_text, anchors = prepare_visual_prompts(visual_prompts, transform)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": prompt_text,
                },
            ],
        }
    ]
    kwargs = {'image_count': 1, 'do_resize': False}
    qwen_inputs = prepare_qwen35_processor_inputs(processor, messages, **kwargs)
    # Same field as training batches; the model does not use it for camera encoding.
    tx, ty = transform.translate_x, transform.translate_y
    qwen_inputs['image_valid_bounds'] = torch.tensor([
        max(0, tx), max(0, ty),
        min(output_width, tx + transform.resized_size_wh[0]),
        min(output_height, ty + transform.resized_size_wh[1]),
    ], dtype=torch.float64)
    if visual_prompts is not None:
        qwen_inputs['visual_prompt_points'] = torch.from_numpy(anchors)
    validate_qwen35_image_grid_matches_raster(
        qwen_inputs,
        (output_width, output_height),
    )
    return WorldGround3DSample(
        qwen_inputs=qwen_inputs,
        category_text=category,
        K=resized_intrinsics,
        image_size=torch.tensor([output_width, output_height], dtype=torch.long),
        targets={},
        geometry_loss_valid=False,
    )


def _restore_prediction_pixel_coordinates(
    record: dict[str, Any],
    *,
    model_size_wh: tuple[int, int],
    source_size_wh: tuple[int, int],
    resize_transform: ResizeCropPadTransform | None = None,
) -> None:
    """Map serialized resize-frame pixel fields back to the source frame."""

    model_width, model_height = model_size_wh
    source_width, source_height = source_size_wh
    if min(model_width, model_height, source_width, source_height) <= 0:
        raise ValueError("model/source image dimensions must be positive")
    if resize_transform is None:
        scale_x = model_width / source_width
        scale_y = model_height / source_height
        translate_x = 0.0
        translate_y = 0.0
    else:
        if resize_transform.source_size_wh != source_size_wh:
            raise ValueError("resize transform source size does not match prediction")
        if resize_transform.output_size_wh != model_size_wh:
            raise ValueError("resize transform canvas does not match prediction")
        scale_x = resize_transform.scale_x
        scale_y = resize_transform.scale_y
        translate_x = resize_transform.translate_x
        translate_y = resize_transform.translate_y
    for collection_name in ("raw_query_decisions", "geometry_predictions"):
        for prediction in record.get(collection_name, ()):
            for field_name in ("box2d_xyxy_pixel", "anchor_points_xy_pixel"):
                values = prediction.get(field_name)
                if values is None:
                    continue
                if len(values) != 4 and field_name == "box2d_xyxy_pixel":
                    raise ValueError(f"{field_name} must contain four coordinates")
                if len(values) != 2 and field_name == "anchor_points_xy_pixel":
                    raise ValueError(f"{field_name} must contain two coordinates")
                prediction[field_name] = [
                    (
                        (float(value) - (translate_x if index % 2 == 0 else translate_y))
                        / (scale_x if index % 2 == 0 else scale_y)
                    )
                    for index, value in enumerate(values)
                ]


def _move_to_device(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    return value


if __name__ == "__main__":
    main()
