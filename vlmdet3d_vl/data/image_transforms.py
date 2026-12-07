# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Generic image transforms shared by the legacy multimodal data loaders."""

from __future__ import annotations

import io
import math
from typing import Any

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode

from vlmdet3d_vl.data.constants import (
    CLIP_MEAN,
    CLIP_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SIGLIP_MEAN,
    SIGLIP_STD,
)


DEFAULT_PATCH_SIZE = 16
DEFAULT_MERGE_SIZE = 2


def simulate_jpeg_degradation(quality: int):
    def jpeg_degrade(image: Image.Image) -> Image.Image:
        with io.BytesIO() as output:
            image.convert("RGB").save(output, format="JPEG", quality=int(quality))
            output.seek(0)
            return Image.open(output).copy()

    return jpeg_degrade


_JPEG_QUALITIES = tuple(range(75, 101))
_JPEG_DEGRADE_FUNCTIONS = {
    quality: simulate_jpeg_degradation(quality) for quality in _JPEG_QUALITIES
}


def build_transform(
    is_train: bool,
    input_size: int,
    pad2square: bool = False,
    normalize_type: str = "imagenet",
    resize: bool = True,
):
    if normalize_type == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif normalize_type == "clip":
        mean, std = CLIP_MEAN, CLIP_STD
    elif normalize_type == "siglip":
        mean, std = SIGLIP_MEAN, SIGLIP_STD
    else:
        raise NotImplementedError(normalize_type)

    to_rgb = T.Lambda(
        lambda image: image.convert("RGB") if image.mode != "RGB" else image
    )
    normalize = T.Normalize(mean=mean, std=std)
    if is_train:
        steps = [
            to_rgb,
            T.RandomChoice(
                [T.Lambda(_JPEG_DEGRADE_FUNCTIONS[value]) for value in _JPEG_QUALITIES]
            ),
        ]
        if resize:
            steps.append(
                T.Resize(
                    (input_size, input_size),
                    interpolation=InterpolationMode.BICUBIC,
                )
            )
        steps.extend([T.ToTensor(), normalize])
        return T.Compose(steps)

    if pad2square:
        steps = [
            to_rgb,
            T.Lambda(
                lambda image: expand2square(
                    image,
                    tuple(int(value * 255) for value in mean),
                )
            ),
            T.Resize(
                (input_size, input_size),
                interpolation=InterpolationMode.BICUBIC,
            ),
            T.ToTensor(),
            normalize,
        ]
        return T.Compose(steps)

    steps = [to_rgb]
    if resize:
        steps.append(
            T.Resize(
                (input_size, input_size),
                interpolation=InterpolationMode.BICUBIC,
            )
        )
    steps.extend([T.ToTensor(), normalize])
    return T.Compose(steps)


def expand2square(
    image: Image.Image,
    background_color: tuple[int, int, int],
) -> Image.Image:
    width, height = image.size
    if width == height:
        return image
    if width > height:
        result = Image.new(image.mode, (width, width), background_color)
        result.paste(image, (0, (width - height) // 2))
        return result
    result = Image.new(image.mode, (height, height), background_color)
    result.paste(image, ((height - width) // 2, 0))
    return result


def preprocess_pixel_values(
    pixel_values: list[torch.Tensor],
    patch_size: int = DEFAULT_PATCH_SIZE,
    merge_size: int = DEFAULT_MERGE_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    flattened_values = []
    grid_shapes = []
    for pixels in pixel_values:
        channels, height, width = pixels.shape
        grid_height = height // patch_size
        grid_width = width // patch_size
        if grid_height % merge_size != 0 or grid_width % merge_size != 0:
            raise ValueError(
                "image grid must be divisible by spatial merge size: "
                f"grid_h={grid_height}, grid_w={grid_width}, "
                f"merge_size={merge_size}"
            )
        flattened = (
            pixels.view(
                channels,
                grid_height // merge_size,
                merge_size,
                patch_size,
                grid_width // merge_size,
                merge_size,
                patch_size,
            )
            .permute(1, 4, 2, 5, 0, 3, 6)
            .reshape(grid_height * grid_width, channels * patch_size**2)
        )
        flattened_values.append(flattened)
        grid_shapes.append([grid_height, grid_width])

    if flattened_values:
        return torch.concat(flattened_values, dim=0), torch.tensor(grid_shapes)
    return torch.empty((0, 0)), torch.empty((0, 2))


def _round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def _ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def _floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 256 * 32 * 32,
    max_pixels: int = 16384 * 32 * 32,
) -> tuple[int, int]:
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            "absolute aspect ratio must be smaller than 200, got "
            f"{max(height, width) / min(height, width)}"
        )
    resized_height = max(factor, _round_by_factor(height, factor))
    resized_width = max(factor, _round_by_factor(width, factor))
    if resized_height * resized_width > max_pixels:
        scale = math.sqrt((height * width) / max_pixels)
        resized_height = max(factor, _floor_by_factor(height / scale, factor))
        resized_width = max(factor, _floor_by_factor(width / scale, factor))
    elif resized_height * resized_width < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        resized_height = _ceil_by_factor(height * scale, factor)
        resized_width = _ceil_by_factor(width * scale, factor)
    return resized_height, resized_width


def smart_resize_with_scale(
    height: int,
    width: int,
    *,
    resize_scale: float = 1.0,
    factor: int = 32,
    min_pixels: int = 256 * 32 * 32,
    max_pixels: int = 16384 * 32 * 32,
) -> tuple[int, int]:
    resize_scale = float(resize_scale)
    if not math.isfinite(resize_scale) or resize_scale <= 0.0:
        raise ValueError(
            f"resize_scale must be finite and positive, got {resize_scale!r}"
        )
    resized_height, resized_width = smart_resize(
        height,
        width,
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    if resize_scale == 1.0:
        return resized_height, resized_width
    scaled_height = max(
        factor,
        _round_by_factor(resized_height * resize_scale, factor),
    )
    scaled_width = max(
        factor,
        _round_by_factor(resized_width * resize_scale, factor),
    )
    return smart_resize(
        scaled_height,
        scaled_width,
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )


def dynamic_preprocess_native_resolution(
    image: Image.Image,
    size_factor: int = 32,
    min_pixels: int = 4 * 32 * 32,
    max_pixels: int = 16384 * 32 * 32,
    resize_scale: float = 1.0,
    **kwargs: Any,
) -> Image.Image:
    del kwargs
    width, height = image.size
    resized_height, resized_width = smart_resize_with_scale(
        height,
        width,
        resize_scale=resize_scale,
        factor=size_factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    return image.resize(
        (resized_width, resized_height),
        resample=Image.Resampling.BICUBIC,
    )


__all__ = [
    "build_transform",
    "dynamic_preprocess_native_resolution",
    "preprocess_pixel_values",
    "smart_resize",
    "smart_resize_with_scale",
]
