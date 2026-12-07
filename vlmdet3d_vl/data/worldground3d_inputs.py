# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Iterable, Mapping, Sequence

import torch


_TOKEN_ROW_KEYS = {
    "input_ids",
    "attention_mask",
    "mm_token_type_ids",
    "token_type_ids",
    "labels",
}
_QWEN_CONCAT_KEYS = {
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "second_per_grid_ts",
}
_CU_SEQLENS_SPELLINGS = ("cu_seqlens", "cu_seq_lens")
_INTEGER_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}


def slice_qwen35_processor_batch(
    qwen_inputs: Mapping[str, Any],
    *,
    offset: int,
    batch_size: int,
) -> dict[str, Any]:
    """Slice physical Qwen rows and their flattened media payload together."""

    input_ids = qwen_inputs.get("input_ids")
    if not torch.is_tensor(input_ids) or input_ids.ndim < 1:
        raise TypeError("qwen_inputs['input_ids'] must be a batched tensor")
    total_rows = int(input_ids.shape[0])
    start, stop = int(offset), int(offset) + int(batch_size)
    if start < 0 or start >= stop or stop > total_rows:
        raise IndexError(
            f"invalid Qwen microbatch slice [{start}:{stop}] for batch {total_rows}"
        )

    media_slices: dict[str, tuple[int, int]] = {}
    grid_slices: dict[str, tuple[int, int]] = {}
    for values_key, grid_key in (
        ("pixel_values", "image_grid_thw"),
        ("pixel_values_videos", "video_grid_thw"),
    ):
        grid_value, values = qwen_inputs.get(grid_key), qwen_inputs.get(values_key)
        if grid_value is None and values is None:
            continue
        if grid_value is None or values is None:
            raise ValueError(f"{values_key} and {grid_key} must be provided together")
        grid = torch.as_tensor(grid_value)
        image_counts = torch.as_tensor(qwen_inputs.get("image_counts", torch.ones(total_rows)), dtype=torch.long).reshape(-1).cpu() if grid_key == "image_grid_thw" else torch.ones(total_rows, dtype=torch.long)
        if image_counts.shape != (total_rows,) or bool((image_counts < 1).any()):
            raise ValueError("image_counts must contain a positive count per sample")
        grid_start = int(image_counts[:start].sum())
        grid_stop = int(image_counts[:stop].sum())
        grid_slices[grid_key] = (grid_start, grid_stop)
        if grid.ndim != 2 or tuple(grid.shape) != (int(image_counts.sum()), 3):
            raise ValueError(
                f"{grid_key} must be one [T,H,W] row per physical sample; "
                f"got {tuple(grid.shape)} for batch {total_rows}"
            )
        if bool((grid <= 0).any().item()):
            raise ValueError(f"{grid_key} dimensions must be positive")
        counts = grid.to(device="cpu", dtype=torch.int64).prod(dim=-1)
        if not torch.is_tensor(values) or values.ndim < 1:
            raise TypeError(f"{values_key} must be a flattened tensor")
        if int(values.shape[0]) != int(counts.sum().item()):
            raise ValueError(
                f"{values_key} has {int(values.shape[0])} rows but {grid_key} "
                f"describes {int(counts.sum().item())}"
            )
        media_slices[values_key] = (
            int(counts[:grid_start].sum().item()),
            int(counts[:grid_stop].sum().item()),
        )

    output: dict[str, Any] = {}
    for key, value in qwen_inputs.items():
        if key in media_slices:
            media_start, media_stop = media_slices[key]
            output[key] = value[media_start:media_stop]
        elif key in {"image_grid_thw", "video_grid_thw"}:
            grid_start, grid_stop = grid_slices[key]
            output[key] = value[grid_start:grid_stop]
        elif key == "position_ids" and torch.is_tensor(value):
            if value.ndim >= 3 and int(value.shape[1]) == total_rows:
                output[key] = value[:, start:stop]
            elif value.ndim >= 1 and int(value.shape[0]) == total_rows:
                output[key] = value[start:stop]
            else:
                raise ValueError(
                    "position_ids has no recognizable physical batch axis: "
                    f"shape={tuple(value.shape)}, batch={total_rows}"
                )
        elif key in _TOKEN_ROW_KEYS:
            if not torch.is_tensor(value) or int(value.shape[0]) != total_rows:
                raise ValueError(
                    f"qwen token field {key!r} must start with batch dimension {total_rows}"
                )
            output[key] = value[start:stop]
        elif torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == total_rows:
            output[key] = value[start:stop]
        elif isinstance(value, tuple) and len(value) == total_rows:
            output[key] = value[start:stop]
        elif isinstance(value, list) and len(value) == total_rows:
            output[key] = value[start:stop]
        elif isinstance(value, Mapping):
            output[key] = {
                nested_key: (
                    nested_value[start:stop]
                    if torch.is_tensor(nested_value)
                    and nested_value.ndim > 0
                    and int(nested_value.shape[0]) == total_rows
                    else nested_value
                )
                for nested_key, nested_value in value.items()
            }
        else:
            output[key] = value
    return output


def prepare_qwen35_processor_inputs(
    processor: Any,
    messages: Any,
    *,
    add_generation_prompt: bool = True,
    require_mm_token_type_ids: bool = True,
    image_count: int | None = None,
    **processor_kwargs: Any,
) -> dict[str, Any]:
    """Run the official Qwen3.5 chat processor for exactly one sample.

    ``apply_chat_template(..., tokenize=True, return_dict=True)`` is the
    supported route because it preserves the processor's image grid, MRoPE
    inputs, and ``mm_token_type_ids``.  Every returned field is copied into the
    result; this helper does not rebuild or filter multimodal metadata.

    Args:
        processor: An official ``AutoProcessor``-compatible object.
        messages: One conversation in the processor's chat-message format.
        add_generation_prompt: Forwarded to ``apply_chat_template``.
        require_mm_token_type_ids: Require the Qwen3.5 multimodal token-type
            row.  Keep this enabled for image grounding.
        **processor_kwargs: Additional processor-call keyword arguments, such
            as padding/truncation controls.  They are forwarded through
            ``apply_chat_template(..., processor_kwargs={...})``.  The
            single-row invariants below may not be overridden.
    """

    apply_chat_template = getattr(processor, "apply_chat_template", None)
    if not callable(apply_chat_template):
        raise TypeError("processor must provide a callable apply_chat_template")

    required_kwargs = {
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
    }
    processor_call_kwargs = dict(processor_kwargs)
    for key, required_value in required_kwargs.items():
        if (
            key in processor_call_kwargs
            and processor_call_kwargs[key] != required_value
        ):
            raise ValueError(
                f"Qwen3.5 WorldGround3D requires {key}={required_value!r}, "
                f"got {processor_call_kwargs[key]!r}"
            )
        processor_call_kwargs.pop(key, None)
    call_kwargs = {
        **required_kwargs,
        "add_generation_prompt": bool(add_generation_prompt),
        "processor_kwargs": processor_call_kwargs,
    }

    encoded = apply_chat_template(messages, **call_kwargs)
    if not isinstance(encoded, Mapping):
        raise TypeError(
            "Qwen3.5 processor must return a mapping when return_dict=True, "
            f"got {type(encoded).__name__}"
        )
    qwen_inputs = dict(encoded)
    if image_count is not None:
        if type(image_count) is not int or image_count not in (1, 2):
            raise ValueError('image_count must be 1 or 2')
        qwen_inputs['image_counts'] = torch.tensor([image_count], dtype=torch.long)
    _validate_qwen_inputs(
        qwen_inputs,
        require_mm_token_type_ids=require_mm_token_type_ids,
    )
    return qwen_inputs


def validate_qwen35_image_grid_matches_raster(
    qwen_inputs: Mapping[str, Any],
    image_size_wh: Sequence[int],
) -> None:

    image_size = _as_image_size(image_size_wh)
    grid = torch.as_tensor(qwen_inputs.get("image_grid_thw"))
    count = int(torch.as_tensor(qwen_inputs.get("image_counts", [1])).sum())
    if tuple(grid.shape) != (count, 3):
        raise ValueError(
            "Qwen3.5 WorldGround3D requires one image_grid_thw row, got "
            f"{tuple(grid.shape)}"
        )
    if bool((grid[:, 0] != 1).any()):
        raise ValueError("Qwen3.5 WorldGround3D requires one temporal image slice")
    processor_size = grid[:, [2, 1]].long() * 16
    if not torch.equal(processor_size.cpu(), image_size.cpu().expand(count, 2)):
        raise RuntimeError(
            "Qwen processor resized the canonical WorldGround3D RGB a second time: "
            f"canonical_wh={image_size.tolist()}, "
            f"processor_wh={processor_size.tolist()}"
        )


# A short alias is useful at dataset call sites while the long name makes the
# official-processor requirement explicit in public APIs and documentation.
prepare_qwen35_inputs = prepare_qwen35_processor_inputs


@dataclass(frozen=True)
class WorldGround3DSample:
    """One aligned image/category grounding example.

    ``qwen_inputs`` must be the output of the official processor for one row.
    """

    qwen_inputs: Mapping[str, Any]
    category_text: str
    K: torch.Tensor
    image_size: torch.Tensor | Sequence[int]
    targets: Any
    geometry_loss_valid: bool = True
    input_camera_intrinsics_mask: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate the sample without modifying or normalizing its tensors."""

        _validate_qwen_inputs(self.qwen_inputs, require_mm_token_type_ids=False)

        if not isinstance(self.category_text, str) or not self.category_text:
            raise ValueError("category_text must be a non-empty string")

        camera = torch.as_tensor(self.K)
        if tuple(camera.shape) != (3, 3):
            raise ValueError(f"K must have shape [3,3], got {tuple(camera.shape)}")
        if not bool(torch.isfinite(camera).all().item()):
            raise ValueError("K must contain only finite values")

        _as_image_size(self.image_size)
        if self.targets is None:
            raise ValueError("targets must be explicit; use an empty container when absent")
        if not isinstance(self.geometry_loss_valid, bool):
            raise TypeError("geometry_loss_valid must be bool")
        if not isinstance(self.input_camera_intrinsics_mask, bool):
            raise TypeError("input_camera_intrinsics_mask must be bool")


@dataclass(frozen=True)
class WorldGround3DBatch:
    """A padded batch whose row ``i`` always corresponds to sample ``i``."""

    qwen_inputs: dict[str, Any]
    category_text: tuple[str, ...]
    K: torch.Tensor
    image_size: torch.Tensor
    targets: tuple[Any, ...]
    geometry_loss_valid_mask: torch.Tensor
    input_camera_intrinsics_mask: torch.Tensor

    @property
    def batch_size(self) -> int:
        return len(self.category_text)

    @property
    def camera_intrinsics(self) -> torch.Tensor:
        """Repository-friendly alias for :attr:`K`."""

        return self.K

    def to_dict(self) -> dict[str, Any]:
        """Return the explicit batch contract as a shallow dictionary."""

        return {field.name: getattr(self, field.name) for field in fields(self)}


class WorldGround3DCollator:
    def __init__(self, pad_token_id: int = 0) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, samples: Sequence[WorldGround3DSample]) -> WorldGround3DBatch:
        return collate_worldground3d_samples(samples, pad_token_id=self.pad_token_id)


class WorldGround3DTrainingCollator(WorldGround3DCollator):
    """InternEvo scheduler adapter returning ``(data, dummy_row_labels)``.

    The scheduler consumes the loss returned by the model, so no external
    token-level label is used.  A one-value row marker is retained
    because the generic trainer accounts samples via ``len(label)``; it never
    enters the model or criterion.  Samples remain separate physical Qwen rows.
    """

    def __call__(
        self,
        samples: Sequence[WorldGround3DSample],
    ) -> tuple[dict[str, Any], torch.Tensor]:
        batch = super().__call__(samples)
        row_markers = torch.zeros(batch.batch_size, dtype=torch.long)
        return batch.to_dict(), row_markers


def collate_worldground3d_samples(
    samples: Sequence[WorldGround3DSample] | Iterable[WorldGround3DSample],
    *,
    pad_token_id: int = 0,
) -> WorldGround3DBatch:

    rows = tuple(samples)
    if not rows:
        raise ValueError("cannot collate an empty WorldGround3D batch")
    for row_index, sample in enumerate(rows):
        if not isinstance(sample, WorldGround3DSample):
            raise TypeError(
                f"sample {row_index} must be WorldGround3DSample, "
                f"got {type(sample).__name__}"
            )
        sample.validate()

    qwen_inputs = _collate_qwen_inputs(
        [sample.qwen_inputs for sample in rows],
        pad_token_id=int(pad_token_id),
    )

    camera_intrinsics = torch.stack(
        [torch.as_tensor(sample.K) for sample in rows], dim=0
    )
    image_size = torch.stack(
        [_as_image_size(sample.image_size) for sample in rows], dim=0
    )
    geometry_loss_valid_mask = torch.tensor(
        [sample.geometry_loss_valid for sample in rows],
        dtype=torch.bool,
    )
    input_camera_intrinsics_mask = torch.tensor(
        [sample.input_camera_intrinsics_mask for sample in rows],
        dtype=torch.bool,
    )
    return WorldGround3DBatch(
        qwen_inputs=qwen_inputs,
        category_text=tuple(sample.category_text for sample in rows),
        K=camera_intrinsics,
        image_size=image_size,
        targets=tuple(sample.targets for sample in rows),
        geometry_loss_valid_mask=geometry_loss_valid_mask,
        input_camera_intrinsics_mask=input_camera_intrinsics_mask,
    )


def _validate_qwen_inputs(
    qwen_inputs: Mapping[str, Any],
    *,
    require_mm_token_type_ids: bool,
) -> None:
    if not isinstance(qwen_inputs, Mapping):
        raise TypeError("qwen_inputs must be a mapping from the official processor")
    for required_key in ("input_ids", "attention_mask"):
        if required_key not in qwen_inputs:
            raise ValueError(f"qwen_inputs is missing required {required_key!r}")

    input_ids = _as_single_qwen_row(qwen_inputs["input_ids"], "input_ids")
    if input_ids.dtype not in _INTEGER_DTYPES:
        raise TypeError("qwen input_ids must have an integer dtype")
    attention_mask = _as_single_qwen_row(
        qwen_inputs["attention_mask"], "attention_mask"
    )
    if attention_mask.shape != input_ids.shape:
        raise ValueError("qwen attention_mask must align exactly with input_ids")

    has_pixels = qwen_inputs.get("pixel_values") is not None
    has_grid = qwen_inputs.get("image_grid_thw") is not None
    if has_pixels != has_grid:
        raise ValueError(
            "official Qwen image inputs must provide pixel_values and "
            "image_grid_thw together"
        )
    has_multimodal_values = has_pixels and has_grid
    if require_mm_token_type_ids or has_multimodal_values:
        if "mm_token_type_ids" not in qwen_inputs:
            raise ValueError(
                "official Qwen3.5 multimodal inputs must preserve "
                "mm_token_type_ids"
            )
    if "mm_token_type_ids" in qwen_inputs:
        mm_token_type_ids = _as_single_qwen_row(
            qwen_inputs["mm_token_type_ids"], "mm_token_type_ids"
        )
        if mm_token_type_ids.shape != input_ids.shape:
            raise ValueError(
                "qwen mm_token_type_ids must align exactly with input_ids"
            )

    if "image_grid_thw" in qwen_inputs and qwen_inputs["image_grid_thw"] is not None:
        grid = torch.as_tensor(qwen_inputs["image_grid_thw"])
        if grid.ndim == 1:
            grid = grid.unsqueeze(0)
        count = torch.as_tensor(qwen_inputs.get("image_counts", [1])).reshape(-1)
        if count.numel() != 1 or int(count[0]) not in (1, 2):
            raise ValueError("one or two images are required per sample")
        if grid.ndim != 2 or tuple(grid.shape) != (int(count[0]), 3):
            raise ValueError(
                "each WorldGround3DSample must contain exactly one Qwen image grid "
                f"row [1,3], got {tuple(grid.shape)}"
            )
        if bool((grid <= 0).any().item()):
            raise ValueError("image_grid_thw dimensions must be positive")
        pixels = torch.as_tensor(qwen_inputs["pixel_values"])
        if pixels.ndim < 1 or int(pixels.shape[0]) != int(grid.prod(-1).sum().item()):
            raise ValueError(
                "pixel_values flattened row count must equal product(image_grid_thw)"
            )

    for key in qwen_inputs:
        if any(spelling in str(key).lower() for spelling in _CU_SEQLENS_SPELLINGS):
            raise ValueError(
                "unsafe concat packing is forbidden for Qwen3.5 hybrid layers: "
                f"remove processor field {key!r}; each WorldGround3DSample already "
                "occupies one physical batch row"
            )


def _collate_qwen_inputs(
    inputs: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int,
) -> dict[str, Any]:
    inputs = [dict(item) for item in inputs]
    for key, default in (
        ('image_counts', torch.ones(1, dtype=torch.long)),
        ('visual_prompt_points', torch.empty(0, 2, dtype=torch.float32)),
    ):
        if any(key in item for item in inputs):
            for item in inputs:
                item.setdefault(key, default)
    for item in inputs:
        _validate_qwen_inputs(item, require_mm_token_type_ids=False)
    reference_keys = set(inputs[0])
    for row_index, item in enumerate(inputs[1:], start=1):
        if set(item) != reference_keys:
            missing = sorted(reference_keys - set(item))
            extra = sorted(set(item) - reference_keys)
            raise ValueError(
                "all qwen_inputs rows must expose identical processor fields; "
                f"row {row_index} missing={missing}, extra={extra}"
            )

    input_rows = [_as_single_qwen_row(item["input_ids"], "input_ids") for item in inputs]
    lengths = [int(row.numel()) for row in input_rows]
    max_length = max(lengths)
    output: dict[str, Any] = {}
    for key in inputs[0]:
        values = [item[key] for item in inputs]
        if key == 'image_valid_bounds':
            output[key] = torch.stack([torch.as_tensor(value).reshape(4) for value in values])
            continue
        if key == 'visual_prompt_points':
            tensors = [torch.as_tensor(value, dtype=torch.float32) for value in values]
            if any(value.ndim != 2 or value.shape[-1] != 2 or len(value) > 100 for value in tensors):
                raise ValueError('visual_prompt_points must be [N,2], N <= 100')
            count = max(1, max(map(len, tensors)))
            points = torch.zeros((len(tensors), count, 2), dtype=torch.float32)
            mask = torch.zeros((len(tensors), count), dtype=torch.bool)
            for row, value in enumerate(tensors):
                points[row, :len(value)] = value
                mask[row, :len(value)] = True
            output[key], output['visual_prompt_mask'] = points, mask
            continue
        if key in _TOKEN_ROW_KEYS:
            if key == "input_ids":
                rows = input_rows
            else:
                rows = [
                    _as_single_qwen_row(value, key, expected_length=length)
                    for value, length in zip(values, lengths)
                ]
            fill_value = -100 if key == "labels" else (
                pad_token_id if key == "input_ids" else 0
            )
            output[key] = _pad_qwen_rows(rows, max_length, fill_value=fill_value)
            continue

        if key == "position_ids":
            output[key] = _pad_position_ids(values, lengths, max_length)
            continue

        if any(spelling in key.lower() for spelling in _CU_SEQLENS_SPELLINGS):
            output[key] = torch.stack(
                [torch.as_tensor(value).reshape(-1) for value in values], dim=0
            )
            continue

        if key == "image_counts":
            output[key] = torch.cat([torch.as_tensor(value).reshape(-1) for value in values])
            continue

        if key in _QWEN_CONCAT_KEYS:
            if any(value is None for value in values):
                raise ValueError(f"qwen processor field {key!r} is missing in a row")
            tensors = [torch.as_tensor(value) for value in values]
            _require_matching_tensor_tail(tensors, key)
            output[key] = torch.cat(tensors, dim=0)
            continue

        if all(isinstance(value, torch.Tensor) for value in values):
            tensors = list(values)
            if all(
                _looks_like_single_token_row(tensor, length)
                for tensor, length in zip(tensors, lengths)
            ):
                rows = [
                    _as_single_qwen_row(tensor, key, expected_length=length)
                    for tensor, length in zip(tensors, lengths)
                ]
                output[key] = _pad_qwen_rows(rows, max_length, fill_value=0)
            elif all(tensor.shape == tensors[0].shape for tensor in tensors):
                output[key] = torch.stack(tensors, dim=0)
            else:
                raise ValueError(
                    f"cannot safely collate variable-shaped qwen processor field {key!r}"
                )
            continue

        # Non-tensor processor metadata remains explicitly row aligned.
        output[key] = tuple(values)
    return output


def _as_single_qwen_row(
    value: Any,
    name: str,
    *,
    expected_length: int | None = None,
) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if tensor.ndim == 2:
        if int(tensor.shape[0]) != 1:
            raise ValueError(
                f"{name} contains {int(tensor.shape[0])} physical rows; "
                "WorldGround3DSample requires exactly one"
            )
        tensor = tensor[0]
    if tensor.ndim != 1:
        raise ValueError(f"{name} must have shape [L] or [1,L], got {tuple(tensor.shape)}")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    if expected_length is not None and int(tensor.numel()) != int(expected_length):
        raise ValueError(
            f"{name} length {int(tensor.numel())} does not match input_ids "
            f"length {int(expected_length)}"
        )
    return tensor


def _pad_qwen_rows(
    rows: Sequence[torch.Tensor],
    max_length: int,
    *,
    fill_value: int,
) -> torch.Tensor:
    first = rows[0]
    output = torch.full(
        (len(rows), max_length),
        fill_value,
        dtype=first.dtype,
        device=first.device,
    )
    for index, row in enumerate(rows):
        if row.dtype != first.dtype or row.device != first.device:
            raise ValueError("qwen token rows must share dtype and device")
        output[index, : int(row.numel())] = row
    return output


def _pad_position_ids(
    values: Sequence[Any],
    lengths: Sequence[int],
    max_length: int,
) -> torch.Tensor:
    normalized: list[torch.Tensor] = []
    for value, length in zip(values, lengths):
        position = torch.as_tensor(value)
        if position.ndim == 3 and int(position.shape[-2]) == 1:
            position = position.squeeze(-2)
        elif position.ndim == 2 and int(position.shape[0]) == 1:
            position = position[0]
        if position.ndim not in (1, 2) or int(position.shape[-1]) != int(length):
            raise ValueError(
                "position_ids must be [L], [1,L], [D,L], or [D,1,L] "
                f"aligned to input_ids; got {tuple(position.shape)}"
            )
        normalized.append(position)
    prefix_shape = normalized[0].shape[:-1]
    if any(position.shape[:-1] != prefix_shape for position in normalized):
        raise ValueError("all qwen position_ids rows must share their coordinate axes")
    padded = []
    for position in normalized:
        item = torch.zeros(
            (*prefix_shape, max_length),
            dtype=position.dtype,
            device=position.device,
        )
        item[..., : int(position.shape[-1])] = position
        padded.append(item)
    if prefix_shape:
        # Qwen multimodal position IDs use [D,B,L].
        return torch.stack(padded, dim=1)
    return torch.stack(padded, dim=0)


def _looks_like_single_token_row(tensor: torch.Tensor, length: int) -> bool:
    return tensor.ndim in (1, 2) and int(tensor.shape[-1]) == int(length) and (
        tensor.ndim == 1 or int(tensor.shape[0]) == 1
    )


def _require_matching_tensor_tail(tensors: Sequence[torch.Tensor], name: str) -> None:
    if any(tensor.ndim == 0 for tensor in tensors):
        raise ValueError(f"qwen processor field {name!r} must have a leading concat axis")
    tail = tensors[0].shape[1:]
    if any(tensor.shape[1:] != tail for tensor in tensors[1:]):
        raise ValueError(f"qwen processor field {name!r} has incompatible trailing shapes")
    if any(tensor.dtype != tensors[0].dtype or tensor.device != tensors[0].device for tensor in tensors[1:]):
        raise ValueError(f"qwen processor field {name!r} must share dtype and device")


def _as_image_size(value: Any) -> torch.Tensor:
    image_size = torch.as_tensor(value)
    if image_size.ndim != 1 or int(image_size.numel()) != 2:
        raise ValueError(
            f"image_size must contain [width,height], got {tuple(image_size.shape)}"
        )
    if torch.is_floating_point(image_size):
        if not bool(torch.isfinite(image_size).all().item()):
            raise ValueError("image_size must contain finite values")
        if not torch.equal(image_size, image_size.round()):
            raise ValueError("image_size width and height must be integer-valued")
    image_size = image_size.to(dtype=torch.long)
    if bool((image_size <= 0).any().item()):
        raise ValueError("image_size width and height must be positive")
    return image_size


__all__ = [
    "WorldGround3DBatch",
    "WorldGround3DCollator",
    "WorldGround3DSample",
    "WorldGround3DTrainingCollator",
    "collate_worldground3d_samples",
    "prepare_qwen35_inputs",
    "prepare_qwen35_processor_inputs",
    "validate_qwen35_image_grid_matches_raster",
]
