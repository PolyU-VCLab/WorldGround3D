# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

import os
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import nn

from .batched_cost import batched_costs
from .box_coder import Box3DCoder, decode_center_offset_asinh, target_projected_centers_norm
from .config import WorldGround3DGeometryConfig
from .utils import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcherNoClass(nn.Module):
    """One-to-one matcher for class-agnostic 2D/3D predictions."""

    def __init__(
        self,
        config: WorldGround3DGeometryConfig | Mapping[str, Any] | None = None,
        box_coder: Box3DCoder | None = None,
    ) -> None:
        super().__init__()
        self.config = (
            config
            if isinstance(config, WorldGround3DGeometryConfig)
            else WorldGround3DGeometryConfig.from_dict(config)
        )
        self.box_coder = box_coder or Box3DCoder(self.config)

    @torch.no_grad()
    def forward(
        self,
        outputs: Mapping[str, torch.Tensor],
        targets: Sequence[Mapping[str, torch.Tensor]],
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        device = outputs["pred_target_logits"].device
        self._validate_batch(outputs, targets, camera_intrinsics, image_size)
        target_cache = self.build_target_cache(
            targets,
            camera_intrinsics,
            image_size,
            device=device,
        )
        return batched_linear_sum_assignment(
            self.compute_costs(outputs, target_cache),
            device=device,
        )

    def _validate_batch(
        self,
        outputs: Mapping[str, torch.Tensor],
        targets: Sequence[Mapping[str, torch.Tensor]],
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
    ) -> None:
        required = (
            "pred_target_logits",
            "pred_box2d",
            "pred_reg3d",
            "pred_reference_points",
        )
        missing = [name for name in required if name not in outputs]
        if missing:
            raise KeyError(f"WorldGround3D geometry matcher outputs are missing {missing}")

        pred_logits = outputs["pred_target_logits"]
        pred_boxes = outputs["pred_box2d"]
        pred_reg3d = outputs["pred_reg3d"]
        references = outputs["pred_reference_points"]
        if pred_logits.ndim != 2:
            raise ValueError(
                "pred_target_logits must have shape [B,Q], got "
                f"{tuple(pred_logits.shape)}"
            )
        batch_size, num_queries = map(int, pred_logits.shape)
        expected_prefix = (batch_size, num_queries)
        if pred_boxes.shape[:2] != expected_prefix or pred_boxes.shape[-1] != 4:
            raise ValueError(
                "pred_box2d must have shape [B,Q,4], got "
                f"{tuple(pred_boxes.shape)}"
            )
        if pred_reg3d.shape[:2] != expected_prefix or pred_reg3d.shape[-1] != 12:
            raise ValueError(
                "pred_reg3d must have shape [B,Q,12], got "
                f"{tuple(pred_reg3d.shape)}"
            )
        if references.shape[:2] != expected_prefix or references.shape[-1] != 2:
            raise ValueError(
                "current one-stage references must have shape [B,Q,2], got "
                f"{tuple(references.shape)}"
            )
        if len(targets) != batch_size:
            raise ValueError(
                "WorldGround3D geometry matcher target batch mismatch: "
                f"targets={len(targets)}, predictions={batch_size}"
            )
        for name, value, tail in (
            ("camera_intrinsics", camera_intrinsics, (3, 3)),
            ("image_size", image_size, (2,)),
        ):
            if int(value.shape[0]) != batch_size or tuple(value.shape[1:]) != tail:
                raise ValueError(
                    f"WorldGround3D geometry matcher {name} must have shape "
                    f"[B,{','.join(map(str, tail))}], got {tuple(value.shape)}"
                )

    @torch.no_grad()
    def build_target_cache(
        self,
        targets: Sequence[Mapping[str, torch.Tensor]],
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> list[Optional[dict[str, torch.Tensor]]]:
        """Encode targets once for matching the final and auxiliary layers."""

        cache: list[Optional[dict[str, torch.Tensor]]] = []
        for batch_idx, target in enumerate(targets):
            num_gt = _target_len(target)
            if num_gt == 0:
                cache.append(None)
                continue

            boxes = self.box_coder.normalize_target_box2d(
                target,
                image_size[batch_idx],
            ).to(device=device, dtype=dtype)
            valid_3d = _target_3d_valid_mask(target, num_gt, device=device)
            entry: dict[str, torch.Tensor] = {
                "boxes": boxes,
                "valid_3d": valid_3d,
                "valid_2d": torch.as_tensor(target.get('gt_2d_valid_mask', torch.ones(num_gt)), device=device, dtype=torch.bool),
                "valid_classification": torch.as_tensor(target.get('gt_classification_valid_mask', torch.ones(num_gt)), device=device, dtype=torch.bool),
            }
            try:
                projected_centers = target_projected_centers_norm(
                    target,
                    camera_intrinsics[batch_idx],
                    image_size[batch_idx],
                    device=device,
                    dtype=dtype,
                )
            except KeyError:
                projected_centers = boxes.new_zeros((num_gt, 2))
                valid_3d = torch.zeros_like(valid_3d)

            projected_finite = torch.isfinite(projected_centers).all(dim=-1)
            entry["valid_3d"] = valid_3d & projected_finite
            entry["projected_centers"] = torch.nan_to_num(
                projected_centers,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            cache.append(entry)
        return cache

    @torch.no_grad()
    def compute_costs(
        self,
        outputs: Mapping[str, torch.Tensor],
        target_cache: Sequence[Optional[Mapping[str, torch.Tensor]]],
    ) -> list[Optional[torch.Tensor]]:
        pred_logits = outputs["pred_target_logits"]
        pred_boxes = outputs["pred_box2d"]
        pred_reg3d = outputs["pred_reg3d"]
        references = outputs["pred_reference_points"]
        if references.shape[-1] != 2:
            raise ValueError(
                "current one-stage references must end with 2 values, got "
                f"{tuple(references.shape)}"
            )
        if len(target_cache) != int(pred_logits.shape[0]):
            raise ValueError(
                "WorldGround3D geometry matcher cache batch mismatch: "
                f"cache={len(target_cache)}, predictions={int(pred_logits.shape[0])}"
            )

        if len(target_cache) > 1 and not _debug_cost_stats_enabled():
            return batched_costs(self, outputs, target_cache)

        costs: list[Optional[torch.Tensor]] = []
        for batch_idx, target in enumerate(target_cache):
            if target is None:
                costs.append(None)
                continue
            costs.append(
                self._pairwise_cost(
                    pred_logits[batch_idx].float(),
                    pred_boxes[batch_idx].float(),
                    pred_reg3d[batch_idx].float(),
                    references[batch_idx].float(),
                    target,
                )
            )
        return costs

    def _pairwise_cost(
        self,
        pred_logits: torch.Tensor,
        pred_boxes: torch.Tensor,
        pred_reg3d: torch.Tensor,
        reference_points: torch.Tensor,
        target: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        target_boxes = target["boxes"]
        num_gt = int(target_boxes.shape[0])

        # FocalLossCost used by PETR/OpenMMLab.  Unlike -sigmoid(logit), this
        # remains informative under the detector's low targetness prior.
        probability = pred_logits.sigmoid().clamp(1e-6, 1.0 - 1e-6)
        alpha = float(self.config.focal_alpha)
        gamma = float(self.config.focal_gamma)
        negative = -(1.0 - probability).log() * (1.0 - alpha) * probability.pow(gamma)
        positive = -probability.log() * alpha * (1.0 - probability).pow(gamma)
        cost_score = (positive - negative)[:, None].expand(-1, num_gt)
        cost_bbox = torch.cdist(pred_boxes, target_boxes, p=1)
        cost_giou = -generalized_box_iou(
            box_cxcywh_to_xyxy(pred_boxes),
            box_cxcywh_to_xyxy(target_boxes),
        )
        cost_bbox = cost_bbox * target.get('valid_2d', torch.ones(num_gt, device=cost_bbox.device)).view(1, -1)
        cost_giou = cost_giou * target.get('valid_2d', torch.ones(num_gt, device=cost_giou.device)).view(1, -1)
        cost_score = cost_score * target.get('valid_classification', torch.ones(num_gt, device=cost_score.device)).view(1, -1)

        cost_center3d = _pairwise_projected_center_cost(
            pred_reg3d,
            reference_points,
            target["projected_centers"],
            center_offset_asinh_scale=self.box_coder.center_offset_asinh_scale,
            center_offset_asinh_clamp=self.box_coder.center_offset_asinh_clamp,
        )
        cost_center3d = cost_center3d * target["valid_3d"].to(
            device=cost_center3d.device,
            dtype=cost_center3d.dtype,
        ).view(1, -1)

        total = (
            float(self.config.score_cost) * cost_score
            + float(self.config.bbox_cost) * cost_bbox
            + float(self.config.giou_cost) * cost_giou
            + float(self.config.center3d_cost) * cost_center3d
        )
        # Fail closed for broken predictions while keeping assignment solvable
        # long enough for the loss's finite checks to report the offending head.
        total = torch.nan_to_num(total, nan=1e6, posinf=1e6, neginf=-1e6)
        _maybe_log_cost_stats(
            cost_score=cost_score,
            cost_bbox=cost_bbox,
            cost_giou=cost_giou,
            cost_center3d=cost_center3d,
            total_cost=total,
            score_weight=float(self.config.score_cost),
            bbox_weight=float(self.config.bbox_cost),
            giou_weight=float(self.config.giou_cost),
            center3d_weight=float(self.config.center3d_cost),
        )
        return total


def prepare_reg3d_for_loss(pred_reg3d: torch.Tensor) -> torch.Tensor:
    """Validate the raw centre/depth/dimensions/continuous-6D prediction."""

    if pred_reg3d.shape[-1] != 12:
        raise ValueError(
            "pred_reg3d must end with 12 values, got "
            f"{tuple(pred_reg3d.shape)}"
        )
    return pred_reg3d


def _pairwise_projected_center_cost(
    pred_reg3d: torch.Tensor,
    reference_points: torch.Tensor,
    target_centers: torch.Tensor,
    *,
    center_offset_asinh_scale: float,
    center_offset_asinh_clamp: float,
) -> torch.Tensor:
    """Compare decoded projected 3D centres in normalized image space."""

    if reference_points.shape[-1] != 2:
        raise ValueError(
            "projected-centre matching requires 2D point references, got "
            f"{tuple(reference_points.shape)}"
        )
    pred_delta = decode_center_offset_asinh(
        pred_reg3d[..., :2],
        scale=center_offset_asinh_scale,
        clamp=center_offset_asinh_clamp,
    )
    pred_centers = reference_points + pred_delta
    target_centers = target_centers.to(
        device=pred_centers.device,
        dtype=pred_centers.dtype,
    )
    return torch.cdist(pred_centers, target_centers, p=1)


def _target_len(target: Mapping[str, torch.Tensor]) -> int:
    for key in (
        "boxes2d_cxcywh",
        "gt_boxes2d_cxcywh",
        "boxes2d_xyxy",
        "gt_boxes2d_xyxy",
    ):
        value = target.get(key)
        if value is not None:
            return int(value.shape[0])
    return 0


def _target_3d_valid_mask(
    target: Mapping[str, torch.Tensor],
    num_gt: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    mask = target.get("gt_3d_valid_mask")
    if mask is None:
        mask = target.get("valid3d_mask")
    if mask is None:
        return torch.ones(num_gt, dtype=torch.bool, device=device)
    mask = torch.as_tensor(mask, device=device, dtype=torch.bool).flatten()
    if int(mask.numel()) != int(num_gt):
        raise ValueError(
            "WorldGround3D geometry gt_3d_valid_mask length mismatch: "
            f"mask={int(mask.numel())}, num_gt={num_gt}"
        )
    return mask


_DEBUG_COST_STATS_COUNT = 0


def _debug_cost_stats_enabled() -> bool:
    value = os.environ.get("WORLDGROUND3D_DEBUG_COST_STATS", "0").strip().lower()
    return value not in ("", "0", "false", "no", "off")


@torch.no_grad()
def _maybe_log_cost_stats(
    *,
    cost_score: torch.Tensor,
    cost_bbox: torch.Tensor,
    cost_giou: torch.Tensor,
    cost_center3d: torch.Tensor,
    total_cost: torch.Tensor,
    score_weight: float,
    bbox_weight: float,
    giou_weight: float,
    center3d_weight: float,
) -> None:
    global _DEBUG_COST_STATS_COUNT  # pylint: disable=global-statement
    if not _debug_cost_stats_enabled():
        return
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if int(torch.distributed.get_rank()) != 0:
            return
    try:
        limit = int(os.environ.get("WORLDGROUND3D_DEBUG_COST_STATS_MAX_CALLS", "16"))
    except ValueError:
        limit = 16
    if _DEBUG_COST_STATS_COUNT >= limit:
        return
    _DEBUG_COST_STATS_COUNT += 1

    def summarize(name: str, tensor: torch.Tensor) -> str:
        flat = tensor.detach().float().reshape(-1)
        flat = flat[torch.isfinite(flat)]
        if flat.numel() == 0:
            return f"{name}=empty"
        absolute = flat.abs()
        return (
            f"{name}:mean={flat.mean().item():.4g},"
            f"abs_mean={absolute.mean().item():.4g},"
            f"max_abs={absolute.max().item():.4g}"
        )

    weighted = (
        cost_score * score_weight,
        cost_bbox * bbox_weight,
        cost_giou * giou_weight,
        cost_center3d * center3d_weight,
    )
    print(
        "[WorldGround3D geometry cost stats] "
        f"call={_DEBUG_COST_STATS_COUNT} "
        + " | ".join(
            [
                summarize("score", weighted[0]),
                summarize("bbox_l1", weighted[1]),
                summarize("giou", weighted[2]),
                summarize("center3d", weighted[3]),
                summarize("total", total_cost),
            ]
        ),
        flush=True,
    )


def batched_linear_sum_assignment(
    costs: Sequence[Optional[torch.Tensor]],
    *,
    device: Optional[torch.device] = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Solve many layer/sample assignments with one device-to-host copy."""

    empty = torch.empty(0, dtype=torch.long, device=device)
    results = [(empty, empty) for _ in costs]
    flat_parts: list[torch.Tensor] = []
    metadata: list[tuple[int, int, int]] = []
    for slot, cost in enumerate(costs):
        if cost is None or cost.numel() == 0:
            continue
        rows, cols = map(int, cost.shape)
        flat_parts.append(cost.detach().reshape(-1).float())
        metadata.append((slot, rows, cols))
    if not flat_parts:
        return results

    flat_cpu = torch.cat(flat_parts).cpu().numpy()
    offset = 0
    for slot, rows, cols in metadata:
        size = rows * cols
        matrix = flat_cpu[offset : offset + size].reshape(rows, cols)
        offset += size
        row_idx, col_idx = _solve_single(matrix)
        results[slot] = (
            torch.as_tensor(row_idx, dtype=torch.long, device=device),
            torch.as_tensor(col_idx, dtype=torch.long, device=device),
        )
    return results


def _solve_single(cost_matrix: Any) -> tuple[Any, Any]:
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        return linear_sum_assignment(cost_matrix)
    except Exception:
        return _greedy_assignment(torch.as_tensor(cost_matrix))


def _greedy_assignment(cost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cost = cost.detach().cpu()
    remaining_rows = set(range(int(cost.shape[0])))
    remaining_cols = set(range(int(cost.shape[1])))
    rows: list[int] = []
    cols: list[int] = []
    while remaining_rows and remaining_cols:
        best: tuple[int, int] | None = None
        best_value: float | None = None
        for row_idx in remaining_rows:
            for col_idx in remaining_cols:
                value = float(cost[row_idx, col_idx])
                if best_value is None or value < best_value:
                    best = (row_idx, col_idx)
                    best_value = value
        if best is None:
            break
        row_idx, col_idx = best
        rows.append(row_idx)
        cols.append(col_idx)
        remaining_rows.remove(row_idx)
        remaining_cols.remove(col_idx)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long)


__all__ = [
    "HungarianMatcherNoClass",
    "batched_linear_sum_assignment",
    "prepare_reg3d_for_loss",
]
