# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Callable inference and WildDet3D-compatible serialization helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import numpy as np

from vlmdet3d_vl.worldground3d_geometry import BOX_CONVENTION, legacy_model_to_lwh, matrix_to_rpy
from .geometry.box_coder import rotation_6d_to_matrix

from .modeling import WorldGround3DForTraining


def load_worldground3d_for_inference(
    sidecar_path: str | Path,
    *,
    torch_dtype: torch.dtype | str | None = torch.bfloat16,
    device: torch.device | str | None = None,
    **kwargs: Any,
) -> WorldGround3DForTraining:
    model = WorldGround3DForTraining.from_pretrained(
        sidecar_path=sidecar_path,
        torch_dtype=torch_dtype,
        device=device,
        **kwargs,
    )
    return model.eval()


@torch.inference_mode()
def predict_worldground3d(
    model: WorldGround3DForTraining,
    batch: Any | None = None,
    **inputs: Any,
) -> dict[str, Any]:
    """Run deterministic primary-group inference and return tensor diagnostics."""

    model.eval()
    output = model(batch=batch, return_worldground3d_outputs=True, **inputs)
    if len(output) < 3 or not isinstance(output[2], dict):
        raise RuntimeError("Qwen3.5 WorldGround3D did not return inference outputs")
    result = output[2]
    if "pred_scores2d" not in result or "pred_boxes3d" not in result:
        raise RuntimeError(
            "WorldGround3D result is missing foreground scores or decoded geometry"
        )
    return result


def serialize_worldground3d_predictions(
    outputs: Mapping[str, Any],
    category_text: str | Sequence[str],
    *,
    top_k: int | None = None,
) -> tuple[dict[str, Any], ...]:
    """Build raw decisions plus the formal AP list for every batch row.

    ``raw_query_decisions`` contains every object query, including padding.
    ``geometry_predictions`` contains all valid primary-group queries and
    preserves the schema consumed by the existing WildDet3D/Omni3D evaluator.
    There is exactly one confidence: ``sigmoid(pred_target_logits)``.
    """

    target_logits = _primary(outputs, "pred_target_logits")
    scores2d = torch.as_tensor(outputs["pred_scores2d"])
    padding = torch.as_tensor(
        outputs["object_query_padding_mask"], dtype=torch.bool
    )
    decoded = outputs.get("pred_boxes3d")
    if not isinstance(decoded, Mapping):
        raise TypeError("outputs['pred_boxes3d'] must be a mapping")
    batch_size, num_queries = map(int, target_logits.shape)
    expected_shape = (batch_size, num_queries)
    if tuple(scores2d.shape) != expected_shape:
        raise ValueError("pred_scores2d must have shape [B,N]")
    if tuple(padding.shape) != expected_shape:
        raise ValueError("object_query_padding_mask must have shape [B,N]")
    valid = ~padding.to(device=target_logits.device)
    provided = scores2d.to(device=target_logits.device, dtype=torch.float32)
    expected = target_logits.float().sigmoid()
    if valid.any() and not torch.equal(provided[valid], expected[valid]):
        raise ValueError(
            "pred_scores2d must equal sigmoid(pred_target_logits) exactly"
        )
    texts = _normalize_texts(category_text, batch_size=batch_size)
    limit = int(outputs.get("inference_topk", 100) if top_k is None else top_k)
    if limit <= 0:
        raise ValueError("top_k must be positive")
    # One device-to-host copy per tensor instead of one per query and field.
    target_logits = target_logits.detach().float().cpu()
    scores2d = scores2d.detach().float().cpu()
    padding = padding.cpu()
    decoded = {
        name: value.detach().float().cpu() if torch.is_tensor(value) else value
        for name, value in decoded.items()
    }

    records: list[dict[str, Any]] = []
    for batch_index in range(batch_size):
        raw: list[dict[str, Any]] = []
        formal_candidates: list[tuple[float, dict[str, Any]]] = []
        for query_index in range(num_queries):
            is_padding = bool(padding[batch_index, query_index])
            probability = _finite_or_none(scores2d[batch_index, query_index])
            item = {
                "query_index": query_index,
                "group_index": 0,
                "valid": not is_padding,
                "padding": is_padding,
                "targetness_logit": _finite_or_none(
                    target_logits[batch_index, query_index]
                ),
                "targetness": probability,
                "score": probability,
            }
            _append_geometry_fields(item, decoded, batch_index, query_index)
            raw.append(item)
            if is_padding or probability is None:
                continue
            formal = {
                "category": texts[batch_index],
                "score": probability,
                "score3d": probability,
                **item,
            }
            formal_candidates.append((float(probability), formal))
        formal_candidates.sort(key=lambda pair: (-pair[0], pair[1]["query_index"]))
        visual_mask = outputs.get('visual_prompt_mask')
        is_visual = visual_mask is not None and bool(torch.as_tensor(visual_mask[batch_index]).any())
        if is_visual:
            # One query per input prompt. Preserve that order and every valid
            # output, independent of confidence and the category top-k setting.
            formal_candidates.sort(key=lambda pair: pair[1]['query_index'])
        records.append(
            {
                "category": texts[batch_index],
                "geometry_predictions": [
                    item for _, item in (formal_candidates if is_visual else formal_candidates[:limit])
                ],
                "raw_query_decisions": raw,
                "num_valid_queries": sum(bool(item["valid"]) for item in raw),
            }
        )
    return tuple(records)


def _primary(
    outputs: Mapping[str, Any],
    name: str,
) -> torch.Tensor:
    value = torch.as_tensor(outputs[name])
    if value.ndim < 3:
        raise ValueError(f"{name} must contain a group axis")
    value = value[:, 0]
    if value.ndim != 2:
        raise ValueError(f"{name} must have shape [B,G,N]")
    return value


def _append_geometry_fields(
    item: dict[str, Any],
    decoded: Mapping[str, Any],
    batch_index: int,
    query_index: int,
) -> None:
    names = {
        "center_cam": "center_cam",
        "dimensions": "dimensions",
        "rotation_sincos": "rotation_sincos",
        "rotation_6d": "rotation_6d",
        "compact": "compact",
        "box2d_xyxy_pixel": "box2d_xyxy_pixel",
        "anchor_points_xy_pixel": "anchor_points_xy_pixel",
    }
    for source, destination in names.items():
        value = decoded.get(source)
        if not torch.is_tensor(value):
            continue
        row = value[batch_index, query_index].detach().float().cpu()
        item[destination] = [float(number) for number in row.reshape(-1).tolist()]
    # Explicit new contract, alongside the checkpoint-compatible evaluator fields.
    # Keep the two rotations scoped separately; they use different local bases.
    if all(name in item for name in ("center_cam", "dimensions", "rotation_6d")):
        rotation = rotation_6d_to_matrix(torch.tensor(item["rotation_6d"])).numpy()
        dimensions, lwh_rotation = legacy_model_to_lwh(item["dimensions"], rotation)
        if (np.isfinite(dimensions).all() and np.isfinite(lwh_rotation).all()
                and np.isfinite(item["center_cam"]).all() and (dimensions > 0).all()):
            item["box_lwh"] = {
                "box_convention": BOX_CONVENTION,
                "center_cam_m": item["center_cam"],
                "dimensions_lwh_m": dimensions.tolist(),
                "rotation_cam": lwh_rotation.tolist(),
                "rotation_rpy_rad": matrix_to_rpy(lwh_rotation).tolist(),
            }


def _finite_or_none(value: torch.Tensor | float) -> float | None:
    number = float(torch.as_tensor(value).detach().float().cpu().item())
    return number if math.isfinite(number) else None


def _normalize_texts(value: str | Sequence[str], *, batch_size: int) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) * batch_size
    result = tuple(str(item) for item in value)
    if len(result) != batch_size:
        raise ValueError("category_text batch length mismatch")
    return result


__all__ = [
    "load_worldground3d_for_inference",
    "predict_worldground3d",
    "serialize_worldground3d_predictions",
]
