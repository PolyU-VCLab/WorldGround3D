# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Prompt templates used by WorldGround3D training and inference.

The strings below are part of the checkpoint contract: changing them changes
the Qwen hidden states the detector was trained on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    from vlmdet3d_vl.data.rgb_intrinsics_resize import ResizeCropPadTransform

CATEGORY_PROMPT_TEMPLATE = "Detect all objects in 3D that match this query: {query}."
VISUAL_PROMPT_HEADER = (
    "Predict one 3D box for each visual prompt, in the given order. "
    "Coordinates are normalized to 0-1000.\n"
)
MAX_VISUAL_PROMPTS = 100


def format_category_prompt(query: Any) -> str:
    query_text = str(query).strip()
    if not query_text:
        query_text = "target"
    return CATEGORY_PROMPT_TEMPLATE.format(query=query_text)


def normalize_visual_prompt(kind: str, coordinates: Any, image_size_wh: Sequence[float]):
    """Quantize one canvas-pixel prompt to 0-1000 units and return its query anchor.

    Text and query anchors use the same quantized coordinates.
    """

    size = np.asarray(image_size_wh, dtype=np.float64)
    coords = np.asarray(coordinates, dtype=np.float64)
    if kind not in ("point", "bbox") or coords.shape != ((2,) if kind == "point" else (4,)):
        raise ValueError("visual prompt must be a point or xyxy bbox")
    if not np.isfinite(coords).all() or (size <= 0).any():
        raise ValueError("invalid visual prompt coordinates/image size")
    if kind == "bbox":
        coords = np.clip(coords, 0, np.tile(size, 2))
        if np.any(coords[2:] <= coords[:2]):
            raise ValueError("bbox prompt is empty or outside the transformed image")
    elif np.any(coords < 0) or np.any(coords > size):
        raise ValueError("point prompt lies outside the transformed image")
    units = np.clip(np.rint(coords / np.tile(size, len(coords) // 2) * 1000), 0, 1000).astype(np.int64)
    if kind == "bbox":
        # Preserve a sub-quantization-width box instead of emitting a zero-area prompt.
        for axis in range(2):
            if units[axis + 2] <= units[axis]:
                units[axis] = min(units[axis], 999)
                units[axis + 2] = units[axis] + 1
        anchor = (units[:2] + units[2:]) / 2000
    else:
        anchor = units / 1000
    return {"type": kind, "coordinates": units.tolist()}, anchor.astype(np.float32)


def format_visual_prompts(prompts: Sequence[Mapping[str, Any]]) -> str:
    return VISUAL_PROMPT_HEADER + "\n".join(
        f"{prompt['type']} {prompt['coordinates']}" for prompt in prompts
    )


def prepare_visual_prompts(
    prompts: Sequence[Mapping[str, Any]],
    transform: ResizeCropPadTransform,
    *,
    units: str = "norm1000",
) -> tuple[str, np.ndarray]:
    """Map source-image prompts into the letterboxed canvas and build their text and anchors."""
    if not 1 <= len(prompts) <= MAX_VISUAL_PROMPTS:
        raise ValueError(f"visual queries need 1-{MAX_VISUAL_PROMPTS} prompts")
    if units not in ("norm1000", "pixel"):
        raise ValueError("visual prompt units must be 'norm1000' or 'pixel'")
    width, height = transform.source_size_wh
    canvas_prompts, anchors = [], []
    for prompt in prompts:
        kind_2d = prompt["type"]
        coords = np.asarray(prompt["coordinates"], dtype=np.float64)
        expected = {"point": (2,), "bbox": (4,)}.get(kind_2d)
        if expected is None or coords.shape != expected or not np.isfinite(coords).all():
            raise ValueError("visual prompts must be {'type': 'point'|'bbox', 'coordinates': [...]}")
        if units == "norm1000":
            if np.any((coords < 0) | (coords > 1000)):
                raise ValueError("norm1000 visual prompt coordinates must lie in [0, 1000]")
            coords = coords.reshape(-1, 2) / 1000.0 * (width, height)
        else:
            coords = coords.reshape(-1, 2)
        if kind_2d == "bbox" and np.any(coords[1] <= coords[0]):
            raise ValueError("bbox prompt must have positive width and height")
        canvas_xy = coords * (transform.scale_x, transform.scale_y) + (transform.translate_x, transform.translate_y)
        normalized, anchor = normalize_visual_prompt(kind_2d, canvas_xy.reshape(-1), transform.output_size_wh)
        canvas_prompts.append(normalized)
        anchors.append(anchor)
    return format_visual_prompts(canvas_prompts), np.asarray(anchors, dtype=np.float32)


__all__ = [
    "CATEGORY_PROMPT_TEMPLATE",
    "MAX_VISUAL_PROMPTS",
    "VISUAL_PROMPT_HEADER",
    "format_category_prompt",
    "format_visual_prompts",
    "normalize_visual_prompt",
    "prepare_visual_prompts",
]
