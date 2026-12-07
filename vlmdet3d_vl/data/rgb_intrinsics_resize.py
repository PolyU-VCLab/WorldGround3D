# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Shared 1024 square RGB and camera-intrinsics transforms."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageOps

if TYPE_CHECKING:
    import torch


WORLDGROUND3D_RESIZE_FACTOR = 32
WORLDGROUND3D_PIXEL_BUDGET = 1024 * 1024
WORLDGROUND3D_MIN_PIXELS = 256 * 32 * 32
WORLDGROUND3D_MAX_PIXELS = 4096 * 1024


@dataclass(frozen=True)
class ResizeCropPadTransform:
    """Exact source-to-canvas affine used by WorldGround3D preprocessing."""

    source_size_wh: tuple[int, int]
    resized_size_wh: tuple[int, int]
    output_size_wh: tuple[int, int]
    scale_x: float
    scale_y: float
    translate_x: float
    translate_y: float


def worldground3d_resize_crop_pad_transform(
    *,
    source_size_wh: tuple[int, int],
    output_size_wh: tuple[int, int] = (1024, 1024),
    resize_scale: float = 1.0,
) -> ResizeCropPadTransform:
    """Resolve the aspect-preserving resize followed by center crop/pad."""

    input_w, input_h = (
        _positive_int(value, "source image dimension") for value in source_size_wh
    )
    output_w, output_h = (
        _positive_int(value, "output image dimension") for value in output_size_wh
    )
    resize_scale = float(resize_scale)
    if not math.isfinite(resize_scale) or resize_scale <= 0.0:
        raise ValueError("resize_scale must be finite and positive")
    jitter_w = max(1, math.ceil(output_w * resize_scale - 0.5))
    jitter_h = max(1, math.ceil(output_h * resize_scale - 0.5))
    output_ratio = jitter_w / jitter_h
    input_ratio = input_w / input_h
    fit_scale = jitter_h / input_h if output_ratio > input_ratio else jitter_w / input_w
    resized_w = max(1, math.ceil(input_w * fit_scale - 0.5))
    resized_h = max(1, math.ceil(input_h * fit_scale - 0.5))
    crop_w = min(resized_w, output_w)
    crop_h = min(resized_h, output_h)
    crop_left = max((resized_w - output_w) // 2, 0)
    crop_top = max((resized_h - output_h) // 2, 0)
    pad_left = (output_w - crop_w) // 2
    pad_top = (output_h - crop_h) // 2
    return ResizeCropPadTransform(
        source_size_wh=(input_w, input_h),
        resized_size_wh=(resized_w, resized_h),
        output_size_wh=(output_w, output_h),
        scale_x=resized_w / input_w,
        scale_y=resized_h / input_h,
        translate_x=float(pad_left - crop_left),
        translate_y=float(pad_top - crop_top),
    )


def worldground3d_resize_crop_pad_rgb_and_intrinsics(
    image: Image.Image,
    camera_intrinsics: Any,
    *,
    output_size_wh: tuple[int, int] = (1024, 1024),
    resize_scale: float = 1.0,
) -> tuple[Image.Image, torch.Tensor, ResizeCropPadTransform]:
    """Apply the exact training canvas transform to RGB and camera K."""

    if not isinstance(image, Image.Image):
        raise TypeError(f"image must be a PIL image, got {type(image).__name__}")
    transform = worldground3d_resize_crop_pad_transform(
        source_size_wh=image.size,
        output_size_wh=output_size_wh,
        resize_scale=resize_scale,
    )
    resized = image.convert("RGB")
    if resized.size != transform.resized_size_wh:
        resized = resized.resize(
            transform.resized_size_wh,
            resample=Image.Resampling.BILINEAR,
        )
    resized_w, resized_h = transform.resized_size_wh
    output_w, output_h = transform.output_size_wh
    crop_left = max((resized_w - output_w) // 2, 0)
    crop_top = max((resized_h - output_h) // 2, 0)
    crop_w = min(resized_w, output_w)
    crop_h = min(resized_h, output_h)
    resized = resized.crop(
        (crop_left, crop_top, crop_left + crop_w, crop_top + crop_h)
    )
    pad_w = output_w - crop_w
    pad_h = output_h - crop_h
    if pad_w or pad_h:
        pad_left = pad_w // 2
        pad_top = pad_h // 2
        resized = ImageOps.expand(
            resized,
            border=(pad_left, pad_top, pad_w - pad_left, pad_h - pad_top),
            fill=(128, 128, 128),  # Qwen mean 0.5: approximately zero after normalization.
        )
    if resized.size != transform.output_size_wh:
        raise RuntimeError("WorldGround3D resize pipeline produced the wrong canvas size")
    camera = scale_camera_intrinsics(
        camera_intrinsics,
        scale_x=transform.scale_x,
        scale_y=transform.scale_y,
    )
    camera[0, 2] += transform.translate_x
    camera[1, 2] += transform.translate_y
    return resized, camera, transform


def resize_camera_intrinsics(
    camera_intrinsics: Any,
    *,
    source_size_wh: tuple[int, int],
    output_size_wh: tuple[int, int],
) -> torch.Tensor:
    """Scale a camera matrix for a full-frame axis-aligned resize."""

    source_width, source_height = (
        _positive_int(value, "source image dimension") for value in source_size_wh
    )
    output_width, output_height = (
        _positive_int(value, "output image dimension") for value in output_size_wh
    )
    return scale_camera_intrinsics(
        camera_intrinsics,
        scale_x=output_width / source_width,
        scale_y=output_height / source_height,
    )


def scale_camera_intrinsics(
    camera_intrinsics: Any,
    *,
    scale_x: float,
    scale_y: float,
) -> torch.Tensor:
    """Left-multiply K by a finite positive axis-aligned resize affine."""

    scale_x = float(scale_x)
    scale_y = float(scale_y)
    if not math.isfinite(scale_x) or not math.isfinite(scale_y):
        raise ValueError("camera resize scales must be finite")
    if scale_x <= 0.0 or scale_y <= 0.0:
        raise ValueError("camera resize scales must be positive")
    import torch

    camera = torch.as_tensor(camera_intrinsics, dtype=torch.float32).clone()
    if tuple(camera.shape) != (3, 3):
        raise ValueError(
            f"camera_intrinsics must have shape [3,3], got {tuple(camera.shape)}"
        )
    if not bool(torch.isfinite(camera).all()):
        raise ValueError("camera_intrinsics must contain only finite values")
    resize_affine = camera.new_tensor(
        [[scale_x, 0.0, 0.0], [0.0, scale_y, 0.0], [0.0, 0.0, 1.0]]
    )
    return resize_affine @ camera


def _positive_int(value: Any, name: str) -> int:
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _round_half_up(value: float) -> int:
    return int(math.ceil(float(value) - 0.5))


__all__ = [
    "WORLDGROUND3D_MAX_PIXELS",
    "WORLDGROUND3D_MIN_PIXELS",
    "WORLDGROUND3D_RESIZE_FACTOR",
    "ResizeCropPadTransform",
    "resize_camera_intrinsics",
    "scale_camera_intrinsics",
    "worldground3d_resize_crop_pad_rgb_and_intrinsics",
    "worldground3d_resize_crop_pad_transform",
]
