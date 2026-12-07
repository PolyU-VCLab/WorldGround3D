from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch


def target_len(target: Mapping[str, torch.Tensor]) -> int:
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


def target_3d_valid_mask(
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
    result = torch.as_tensor(mask, device=device, dtype=torch.bool).flatten()
    if int(result.numel()) != int(num_gt):
        raise ValueError(
            "DN gt_3d_valid_mask length mismatch: "
            f"mask={int(result.numel())}, num_gt={int(num_gt)}"
        )
    return result


def sample_valid_mask(
    targets: Sequence[Mapping[str, torch.Tensor]],
    *,
    batch_size: int,
    device: torch.device,
    sample_valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    if sample_valid_mask is not None:
        result = sample_valid_mask.to(device=device, dtype=torch.bool).flatten()
        if int(result.numel()) != int(batch_size):
            raise ValueError(
                "DN sample-valid mask batch mismatch: "
                f"mask={int(result.numel())}, batch={int(batch_size)}"
            )
        return result
    return torch.tensor(
        [bool(target.get("valid", True)) for target in targets],
        dtype=torch.bool,
        device=device,
    )


def num_negative_slots(negative_ratio: float) -> int:
    ratio = float(negative_ratio)
    return 0 if ratio <= 0.0 else max(1, int(math.ceil(ratio)))


def jitter_points(
    boxes_cxcywh: torch.Tensor,
    *,
    noise_scale: float,
    negative: bool,
) -> torch.Tensor:
    boxes = boxes_cxcywh.clamp(0.0, 1.0)
    if boxes.numel() == 0:
        return boxes[..., :2]
    center = boxes[..., :2]
    scale = float(noise_scale)
    if scale <= 0.0:
        return center
    size = boxes[..., 2:].clamp_min(1e-3)
    if negative:
        direction = torch.where(
            torch.rand_like(center) < 0.5,
            -torch.ones_like(center),
            torch.ones_like(center),
        )
        minimum = 0.5 * size
        maximum = (1.0 + scale) * size
        delta = direction * (
            minimum + torch.rand_like(center) * (maximum - minimum).clamp_min(1e-3)
        )
    else:
        delta = (torch.rand_like(center) * 2.0 - 1.0) * size * (0.5 * scale)
    return (center + delta).clamp(0.0, 1.0)


def build_attention_mask(
    *,
    dn_size: int,
    group_size: int,
    num_groups: int,
    num_matching_queries: int,
    device: torch.device,
) -> torch.Tensor:
    total = int(dn_size) + int(num_matching_queries)
    mask = torch.zeros((total, total), device=device, dtype=torch.bool)
    if int(dn_size) <= 0:
        return mask
    mask[int(dn_size) :, : int(dn_size)] = True
    for group_idx in range(int(num_groups)):
        start = group_idx * int(group_size)
        stop = start + int(group_size)
        if start > 0:
            mask[start:stop, :start] = True
        if stop < int(dn_size):
            mask[start:stop, stop : int(dn_size)] = True
    return mask


def fourier_encode(values: torch.Tensor, *, num_frequencies: int) -> torch.Tensor:
    values = values.clamp(0.0, 1.0)
    if int(num_frequencies) <= 0:
        return values
    frequencies = 2.0 ** torch.arange(
        int(num_frequencies), device=values.device, dtype=values.dtype
    )
    angles = values.unsqueeze(-1) * frequencies * math.pi
    encoded = torch.cat(
        [values.unsqueeze(-1), angles.sin(), angles.cos()], dim=-1
    )
    return encoded.flatten(-2)
