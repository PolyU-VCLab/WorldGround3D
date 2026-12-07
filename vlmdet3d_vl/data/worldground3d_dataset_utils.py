# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Shared lightweight helpers for WorldGround3D dataset builders."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class WorldGround3DImageAugmentation:
    """Resolved per-sample image augmentation descriptor."""

    policy: str
    resize_scale: float = 1.0
    seed: int = 0


def _parse_batch_index(
    index: Any,
    *,
    augmentation_policy: str,
) -> tuple[int, WorldGround3DImageAugmentation, bool]:
    resize_scale = 1.0
    keep_intrinsics = True
    augmentation_seed = 0
    if isinstance(index, (tuple, list)):
        if len(index) == 2:
            index, resize_scale = index
        elif len(index) == 3:
            index, resize_scale, keep_intrinsics = index
        elif len(index) == 4:
            index, resize_scale, keep_intrinsics, augmentation_seed = index
        else:
            raise ValueError(
                "WorldGround3D augmented index must be (row, scale[, keep_intrinsics]) "
                "with optional augmentation seed"
            )
    resize_scale = float(resize_scale)
    if not math.isfinite(resize_scale) or resize_scale <= 0.0:
        raise ValueError("WorldGround3D resize_scale must be finite and positive")
    if not isinstance(keep_intrinsics, (bool, np.bool_)):
        raise TypeError("keep_intrinsics must be bool")
    if augmentation_policy != "wilddet3d_square":
        raise ValueError("Only wilddet3d_square preprocessing is supported")
    return (
        int(index),
        WorldGround3DImageAugmentation(
            policy="wilddet3d_square",
            resize_scale=resize_scale,
            seed=int(augmentation_seed),
        ),
        bool(keep_intrinsics),
    )


def _load_official_processor(
    model_id: str,
    *,
    revision: str | None,
    min_pixels: int,
    max_pixels: int,
) -> Any:
    try:
        from transformers import AutoProcessor
    except ImportError as error:
        raise RuntimeError(
            "loading the official Qwen3.5 processor requires transformers; "
            "install the repository's pinned target environment"
        ) from error
    kwargs: dict[str, Any] = {
        "min_pixels": int(min_pixels),
        "max_pixels": int(max_pixels),
    }
    if revision is not None:
        kwargs["revision"] = revision
    return AutoProcessor.from_pretrained(model_id, **kwargs)


__all__ = [
    "WorldGround3DImageAugmentation",
    "_load_official_processor",
    "_parse_batch_index",
]
