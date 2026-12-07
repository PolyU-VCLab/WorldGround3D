"""Pure GroundVerse visibility and atomic-index helpers.

Omni3D evaluation prefers truncated 2D boxes, then projected boxes, and finally
tight/modal boxes.  Every candidate must have a positive intersection with the
RGB raster before it can supervise detection.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np


VALID_GROUNDING_INDEX_NAME = "grounding.valid.npy"
VISIBLE_BOX_KEYS = (
    "bbox2d_trunc_xyxy",
    "bbox2d_proj_xyxy",
    "bbox2d_tight_xyxy",
)

# Omni3D train-time validity policy: relaxed config defaults for truncation,
# visibility, and maximum depth; Base.yaml's minimum visible height; and the
# official loader's fixed 1.5x maximum height.  These are quality gates, not
# physical priors on particular categories or sensor domains.
OMNI3D_TRAIN_MAX_DEPTH_M = 1e8
OMNI3D_TRAIN_MAX_DEPTH_ERROR = 0.5
OMNI3D_TRAIN_TRUNCATION_THRESHOLD = 0.99
OMNI3D_TRAIN_VISIBILITY_THRESHOLD = 0.01
OMNI3D_TRAIN_MIN_BOX_HEIGHT_RATIO = 0.05
OMNI3D_TRAIN_MAX_BOX_HEIGHT_RATIO = 1.5


def clipped_visible_box_xyxy(
    instance: Mapping[str, Any],
    image_size_wh: Sequence[float] | np.ndarray,
) -> list[float] | None:
    """Return the first visible Omni3D box, clipped to ``[0,W] x [0,H]``.

    The order matches the repository's official Omni3D evaluator fallback:
    truncated, projected, then tight/modal.
    """

    pair = _visible_box_pair_xyxy(instance, image_size_wh)
    return None if pair is None else pair[1]


def unclipped_visible_box_xyxy(
    instance: Mapping[str, Any],
    image_size_wh: Sequence[float] | np.ndarray,
) -> list[float] | None:
    """Return the source coordinates of the candidate used by the 2D target."""

    pair = _visible_box_pair_xyxy(instance, image_size_wh)
    return None if pair is None else pair[0]


def _visible_box_pair_xyxy(
    instance: Mapping[str, Any],
    image_size_wh: Sequence[float] | np.ndarray,
) -> tuple[list[float], list[float]] | None:
    image_size = _finite_vector(image_size_wh, 2)
    if image_size is None:
        return None
    width, height = image_size
    if width <= 0.0 or height <= 0.0:
        return None

    for key in VISIBLE_BOX_KEYS:
        source_box = _finite_vector(instance.get(key), 4)
        if source_box is None:
            continue
        x1 = min(max(source_box[0], 0.0), width)
        y1 = min(max(source_box[1], 0.0), height)
        x2 = min(max(source_box[2], 0.0), width)
        y2 = min(max(source_box[3], 0.0), height)
        if x2 > x1 and y2 > y1:
            return source_box, [x1, y1, x2, y2]
    return None


def visible_grounding_instance_indices(
    instances: Sequence[Mapping[str, Any]],
    image_size_wh: Sequence[float] | np.ndarray,
    *,
    category_name: str | None = None,
    candidate_indices: Sequence[int] | None = None,
) -> list[int]:
    """Select category-aligned instance indices with visible 2D supervision."""

    if candidate_indices is None:
        indices = range(len(instances))
    else:
        indices = (int(value) for value in candidate_indices)
    category = None if category_name is None else str(category_name).casefold()
    visible: list[int] = []
    for index in indices:
        if index < 0 or index >= len(instances):
            continue
        instance = instances[index]
        if category is not None and str(
            instance.get("category_name") or ""
        ).casefold() != category:
            continue
        if clipped_visible_box_xyxy(instance, image_size_wh) is not None:
            visible.append(index)
    return visible


def omni3d_train_3d_is_ignored(
    instance: Mapping[str, Any],
    *,
    source_box_xyxy: Sequence[float] | np.ndarray,
    image_size_wh: Sequence[float] | np.ndarray,
) -> bool:
    """Apply Omni3D's train-time quality rules to 3D supervision only.

    Missing optional sensor-quality fields retain supervision, matching the
    official sentinel convention.  Present but malformed values are rejected
    defensively.  Positive dimensions have no category-dependent magnitude
    cutoff, so genuinely thin planar objects remain valid.  Box-height ratios
    use the selected source annotation before clipping, as Omni3D does.
    """

    if not bool(instance.get("valid_3d")):
        return True
    quality = instance.get("quality")
    if quality is None:
        quality = {}
    elif not isinstance(quality, Mapping):
        return True
    if bool(quality.get("behind_camera", False)):
        return True

    center = _finite_vector(instance.get("center_cam_m"), 3)
    raw_dims = _finite_vector(instance.get("dimensions_whl_m"), 3)
    corners = _finite_vector(instance.get("corners_cam_m"), 24)
    if center is None or raw_dims is None or corners is None:
        return True
    if center[2] <= 0.0 or center[2] > OMNI3D_TRAIN_MAX_DEPTH_M:
        return True
    if min(raw_dims) <= 0.0:
        return True

    for key in (
        "lidar_pts",
        "segmentation_pts",
        "depth_error",
        "truncation",
        "visibility",
    ):
        present, value = _optional_finite_number(quality, key)
        if present and value is None:
            return True
        if not present:
            continue
        assert value is not None
        if key in ("lidar_pts", "segmentation_pts") and value == 0.0:
            return True
        if key == "depth_error" and value > OMNI3D_TRAIN_MAX_DEPTH_ERROR:
            return True
        if (
            key == "truncation"
            and value >= 0.0
            and value >= OMNI3D_TRAIN_TRUNCATION_THRESHOLD
        ):
            return True
        if (
            key == "visibility"
            and value >= 0.0
            and value <= OMNI3D_TRAIN_VISIBILITY_THRESHOLD
        ):
            return True

    image_size = _finite_vector(image_size_wh, 2)
    box = _finite_vector(source_box_xyxy, 4)
    if image_size is None or box is None or min(image_size) <= 0.0:
        return True
    box_height_ratio = (box[3] - box[1]) / image_size[1]
    if box_height_ratio <= OMNI3D_TRAIN_MIN_BOX_HEIGHT_RATIO:
        return True
    if box_height_ratio >= OMNI3D_TRAIN_MAX_BOX_HEIGHT_RATIO:
        return True
    return False


def validate_valid_grounding_rows(
    rows: Any,
    *,
    raw_length: int,
    path: str | os.PathLike[str] | None = None,
) -> np.ndarray:
    """Validate a raw-row mapping used as the filtered GroundVerse view."""

    values = np.asanyarray(rows)
    label = str(path) if path is not None else VALID_GROUNDING_INDEX_NAME
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError(f"{label} must be a one-dimensional integer array")
    if values.size:
        as_int64 = np.asarray(values, dtype=np.int64)
        if int(as_int64[0]) < 0 or int(as_int64[-1]) >= int(raw_length):
            raise ValueError(
                f"{label} contains rows outside [0,{int(raw_length)})"
            )
        if bool((np.diff(as_int64) <= 0).any()):
            raise ValueError(f"{label} must be strictly increasing with no duplicates")
    return values


def atomic_save_npy(path: str | os.PathLike[str], values: Any) -> None:
    """Durably replace a NumPy sidecar without exposing a partial file."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary_name = handle.name
            np.save(handle, np.asarray(values), allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
        temporary_name = None
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        except (AttributeError, OSError):
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def _finite_vector(value: Any, width: int) -> list[float] | None:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size != width or not bool(np.isfinite(array).all()):
        return None
    return [float(item) for item in array]


def _optional_finite_number(
    values: Mapping[str, Any], key: str
) -> tuple[bool, float | None]:
    if key not in values or values[key] is None:
        return False, None
    try:
        value = float(values[key])
    except (TypeError, ValueError):
        return True, None
    if not bool(np.isfinite(value)):
        return True, None
    return True, value


__all__ = [
    "OMNI3D_TRAIN_MAX_BOX_HEIGHT_RATIO",
    "OMNI3D_TRAIN_MAX_DEPTH_ERROR",
    "OMNI3D_TRAIN_MAX_DEPTH_M",
    "OMNI3D_TRAIN_MIN_BOX_HEIGHT_RATIO",
    "OMNI3D_TRAIN_TRUNCATION_THRESHOLD",
    "OMNI3D_TRAIN_VISIBILITY_THRESHOLD",
    "VALID_GROUNDING_INDEX_NAME",
    "atomic_save_npy",
    "clipped_visible_box_xyxy",
    "omni3d_train_3d_is_ignored",
    "unclipped_visible_box_xyxy",
    "validate_valid_grounding_rows",
    "visible_grounding_instance_indices",
]


def balanced_omni3d_3d_is_ignored(instance, *, transformed_box_xyxy, image_size_wh):
    """Quality gate only: caller must also retain package and geometry masks.

    Unlike the legacy gate, a behind_camera flag alone is not disqualifying,
    and the 5% height cutoff is replaced by 8 pixels on BOTH augmented axes.
    Original quality fields and pre-augmentation box height retain their units.
    """
    box = _finite_vector(transformed_box_xyxy, 4)
    if box is None or min(box[2] - box[0], box[3] - box[1]) < 8.0:
        return True
    quality = instance.get('quality') or {}
    if not isinstance(quality, Mapping):
        return True
    for key in ('lidar_pts', 'segmentation_pts', 'depth_error', 'truncation', 'visibility'):
        present, value = _optional_finite_number(quality, key)
        if not present:
            continue
        if value is None:
            return True
        if key in ('lidar_pts', 'segmentation_pts') and value == 0:
            return True
        if key == 'depth_error' and value > OMNI3D_TRAIN_MAX_DEPTH_ERROR:
            return True
        if key == 'truncation' and value >= OMNI3D_TRAIN_TRUNCATION_THRESHOLD:
            return True
        if key == 'visibility' and 0 <= value <= OMNI3D_TRAIN_VISIBILITY_THRESHOLD:
            return True
    # Migration may clip/refill boxes: use source provenance when available.
    source_boxes = instance.get('provenance', {}).get('source_bbox2d') or instance
    source_box = unclipped_visible_box_xyxy(source_boxes, image_size_wh)
    size = _finite_vector(image_size_wh, 2)
    if source_box is not None and size is not None and size[1] > 0:
        if (source_box[3] - source_box[1]) / size[1] >= OMNI3D_TRAIN_MAX_BOX_HEIGHT_RATIO:
            return True
    return False
