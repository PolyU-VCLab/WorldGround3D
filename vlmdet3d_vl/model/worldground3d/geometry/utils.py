# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        layers = []
        for layer_idx in range(num_layers):
            in_dim = input_dim if layer_idx == 0 else hidden_dim
            out_dim = output_dim if layer_idx == num_layers - 1 else hidden_dim
            layers.append(nn.Linear(in_dim, out_dim))
            if layer_idx != num_layers - 1:
                layers.append(nn.GELU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def masked_mean(
    values: torch.Tensor,
    mask: Optional[torch.Tensor],
    dim: int,
    keepdim: bool = False,
) -> torch.Tensor:
    if mask is None:
        return values.mean(dim=dim, keepdim=keepdim)
    mask = mask.to(device=values.device, dtype=values.dtype)
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    total = (values * mask).sum(dim=dim, keepdim=keepdim)
    denom = mask.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)
    return total / denom


def pad_sequence_list(
    tensors: Sequence[torch.Tensor],
    pad_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not tensors:
        raise ValueError("pad_sequence_list requires at least one tensor")
    max_len = max(int(t.shape[0]) for t in tensors)
    if max_len == 0:
        max_len = 1
    trailing = tensors[0].shape[1:]
    out = tensors[0].new_full((len(tensors), max_len, *trailing), pad_value)
    mask = torch.zeros((len(tensors), max_len), dtype=torch.bool, device=tensors[0].device)
    for i, tensor in enumerate(tensors):
        n = int(tensor.shape[0])
        if n > 0:
            out[i, :n] = tensor
            mask[i, :n] = True
    return out, mask


def as_list_of_ints(value: int | Iterable[int]) -> list[int]:
    if isinstance(value, int):
        return [int(value)]
    return [int(v) for v in value]


def infer_square_spatial_shape(num_tokens: int) -> tuple[int, int]:
    side = int(round(math.sqrt(float(num_tokens))))
    if side * side != int(num_tokens):
        raise ValueError(f"cannot infer square image grid from {num_tokens} tokens")
    return side, side


def normalize_image_size(
    image_size: torch.Tensor | Sequence[Sequence[float]] | Sequence[float],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    size = torch.as_tensor(image_size, device=device, dtype=dtype)
    if size.ndim > 2 and size.shape[0] == 1:
        size = size.squeeze(0)
    if size.ndim == 1:
        size = size.view(1, -1).expand(batch_size, -1)
    if size.ndim == 2 and size.shape[0] == 1 and int(batch_size) != 1:
        size = size.expand(int(batch_size), -1)
    if size.ndim != 2:
        raise ValueError(f"image_size must have shape [B,2], got {tuple(size.shape)}")
    if size.shape[-1] != 2:
        raise ValueError(f"image_size must end with 2 values, got {tuple(size.shape)}")
    if size.shape[0] != int(batch_size):
        raise ValueError(
            f"image_size batch size mismatch: image_size={tuple(size.shape)}, batch={int(batch_size)}"
        )
    return size


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    half_w = w * 0.5
    half_h = h * 0.5
    return torch.stack((cx - half_w, cy - half_h, cx + half_w, cy + half_h), dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(
        ((x1 + x2) * 0.5, (y1 + y2) * 0.5, (x2 - x1), (y2 - y1)),
        dim=-1,
    )


def normalize_xyxy_boxes(boxes_xyxy: torch.Tensor, image_size: torch.Tensor) -> torch.Tensor:
    scale = torch.stack(
        (image_size[..., 0], image_size[..., 1], image_size[..., 0], image_size[..., 1]),
        dim=-1,
    )
    while scale.ndim < boxes_xyxy.ndim:
        scale = scale.unsqueeze(-2)
    return boxes_xyxy / scale.clamp_min(1.0)


def denormalize_xyxy_boxes(boxes_xyxy_norm: torch.Tensor, image_size: torch.Tensor) -> torch.Tensor:
    scale = torch.stack(
        (image_size[..., 0], image_size[..., 1], image_size[..., 0], image_size[..., 1]),
        dim=-1,
    )
    while scale.ndim < boxes_xyxy_norm.ndim:
        scale = scale.unsqueeze(-2)
    return boxes_xyxy_norm * scale


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    wh = (boxes[..., 2:] - boxes[..., :2]).clamp_min(0)
    return wh[..., 0] * wh[..., 1]


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]

    union = area1[:, None] + area2[None, :] - inter
    iou = inter / union.clamp_min(1e-7)

    lt_enclose = torch.minimum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb_enclose = torch.maximum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh_enclose = (rb_enclose - lt_enclose).clamp_min(0)
    area_enclose = wh_enclose[..., 0] * wh_enclose[..., 1]
    return iou - (area_enclose - union) / area_enclose.clamp_min(1e-7)
