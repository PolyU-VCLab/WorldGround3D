# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Small, model-agnostic helpers for distributed scalar loss logging."""

from __future__ import annotations

from numbers import Real
from typing import Any, Mapping, MutableMapping

import torch


def scale_log_values(
    values: Mapping[str, Any],
    divisor: int | float,
) -> dict[str, torch.Tensor | float]:
    """Scale scalar logs without mutating tensors owned by the model output."""

    divisor = float(divisor)
    if divisor <= 0.0:
        raise ValueError(f"log divisor must be positive, got {divisor}")
    scaled: dict[str, torch.Tensor | float] = {}
    for key, value in values.items():
        if torch.is_tensor(value):
            if value.numel() != 1:
                raise ValueError(
                    f"log value {key!r} must be scalar, got shape {tuple(value.shape)}"
                )
            if not torch.is_floating_point(value):
                value = value.float()
            scaled[key] = value / divisor
        elif isinstance(value, Real):
            scaled[key] = float(value) / divisor
        else:
            raise TypeError(
                f"log value {key!r} must be a scalar tensor or number, "
                f"got {type(value).__name__}"
            )
    return scaled


def accumulate_log_values(
    accumulator: MutableMapping[str, Any],
    values: Mapping[str, Any],
) -> None:
    """Add every current-microbatch log into ``accumulator``."""

    for key, value in values.items():
        accumulator[key] = accumulator.get(key, 0) + value


def floating_log_tensor(value: Any, *, key: str, device: torch.device) -> torch.Tensor:
    """Return a scalar floating tensor accepted by distributed AVG reduction."""

    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(
                f"log value {key!r} must be scalar, got shape {tuple(value.shape)}"
            )
        if not torch.is_floating_point(value):
            value = value.float()
        return value
    if isinstance(value, Real):
        return torch.tensor(float(value), dtype=torch.float32, device=device)
    raise TypeError(
        f"log value {key!r} must be a scalar tensor or number, "
        f"got {type(value).__name__}"
    )


__all__ = ["accumulate_log_values", "floating_log_tensor", "scale_log_values"]
