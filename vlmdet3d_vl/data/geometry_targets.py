# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Tar-native Omni3D geometry sample and target extraction.

This module reads raw ``.ann.msgpack`` records directly from Omni3D tar shards.
It intentionally does not consume conversation-style JSONL records.
"""

from __future__ import annotations

import io
import os
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

import msgpack
import numpy as np
import torch
from PIL import Image

from .image_io import read_tar_member_bytes
from .rgb_intrinsics_resize import scale_camera_intrinsics

DEPTH_OVERRIDE_ROOT_ENV = "GROUNDING3D_DEPTH_OVERRIDE_ROOT"
DEFAULT_OMNI3D_TAR_ROOT = str(
    (Path(__file__).resolve().parents[2].parent / "data" / "ug3d_omni3d_final").resolve()
)
DEFAULT_GEOMETRY_SOURCES: tuple[str, ...] = ()
INLINE_2D_ONLY_FORMAT = "inline_2d_only_v1"


@dataclass(frozen=True)
class DepthBoxVisibilityConfig:
    min_valid_pixels: int = 16
    min_inside_pixels: int = 8
    min_inside_ratio: float = 0.01
    max_front_ratio: float = 0.70
    box_margin_m: float = 0.15
    front_margin_m: float = 0.25
    max_samples: int = 4096


@dataclass(frozen=True)
class InstanceDepthMaskConfig:
    """Config for extracting instance masks from depth + 2D/3D boxes."""

    box_margin_m: float = 0.10
    min_mask_pixels: int = 1
    chunk_pixels: int = 1048576
    resolve_overlaps: bool = True
    refine_depth_edges: bool = False
    depth_edge_abs_threshold_m: float = 0.10
    depth_edge_rel_threshold: float = 0.05
    depth_refine_abs_margin_m: float = 0.20
    depth_refine_rel_margin: float = 0.08
    depth_refine_front_quantile: float = 35.0
    depth_refine_min_seed_pixels: int = 4
    depth_refine_min_keep_ratio: float = 0.02
    depth_refine_fill_holes: bool = True
    depth_refine_expand: bool = False


@dataclass(frozen=True)
class TarGeometrySample:
    tar_path: str
    ann_member: str
    rgb_member: str
    stem: str
    category_name: str
    instance_ids: tuple[str, ...]
    frame_id: str
    source: str
    split: str
    image_width: int
    image_height: int
    depth_member: str | None = None
    instance_indices: tuple[int, ...] = ()
    ignore_instance_ids: tuple[str, ...] = ()
    ignore_instance_indices: tuple[int, ...] = ()
    wilddet3d_split_group: str | None = None

    @property
    def image_uri(self) -> str:
        return f"tar://{self.tar_path}::{self.rgb_member}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["instance_ids"] = list(self.instance_ids)
        data["instance_indices"] = list(self.instance_indices)
        data["ignore_instance_ids"] = list(self.ignore_instance_ids)
        data["ignore_instance_indices"] = list(self.ignore_instance_indices)
        data["image_uri"] = self.image_uri
        return data


def list_omni3d_tar_shards(
    root: str = DEFAULT_OMNI3D_TAR_ROOT,
    *,
    split: str = "train",
) -> list[str]:
    shard_dir = Path(root) / "shards" / "base" / split
    return sorted(str(path) for path in shard_dir.glob("*.tar"))


def iter_tar_geometry_samples(
    tar_paths: str | Sequence[str],
    *,
    categories: Optional[Iterable[str]] = None,
    sources: Optional[Iterable[str]] = None,
    require_depth: bool = True,
    min_depth_valid_ratio: float = 0.0,
    depth_box_filter: bool = True,
    depth_box_config: DepthBoxVisibilityConfig | None = None,
    max_frames_per_tar: int | None = None,
    wilddet3d_split_groups: Optional[Iterable[str]] = None,
) -> Iterator[TarGeometrySample]:
    """Yield one sample per ``(frame, category)`` directly from tar annotations.

    By default all Omni3D sources present in the tar shards are scanned. Pass
    ``sources=...`` only when a source-level subset is explicitly desired.
    Frames without usable depth are skipped when ``require_depth=True``.
    """
    if isinstance(tar_paths, str):
        paths = [tar_paths]
    else:
        paths = list(tar_paths)
    category_filter = None
    if categories is not None:
        category_filter = {str(category).lower() for category in categories}
        if not category_filter:
            category_filter = None
    source_filter = None
    if sources is not None:
        source_filter = {str(source).lower() for source in sources}
        if not source_filter:
            source_filter = None
    split_group_filter = None
    if wilddet3d_split_groups is not None:
        split_group_filter = {
            str(split_group).strip().lower()
            for split_group in wilddet3d_split_groups
            if str(split_group).strip()
        }
        if not split_group_filter:
            split_group_filter = None
    for tar_path in paths:
        tar_path = _remap_data_root(str(tar_path))
        with tarfile.open(tar_path, "r") as handle:
            file_members = {member.name for member in handle.getmembers() if member.isfile()}
            ann_members = sorted(
                member
                for member in file_members
                if member.endswith(".ann.msgpack")
            )
            if max_frames_per_tar is not None:
                ann_members = ann_members[: int(max_frames_per_tar)]
            for ann_member in ann_members:
                extracted = handle.extractfile(ann_member)
                if extracted is None:
                    continue
                ann = msgpack.unpackb(extracted.read(), raw=False)
                yield from _samples_from_ann(
                    tar_path,
                    ann_member,
                    ann,
                    tar_handle=handle,
                    category_filter=category_filter,
                    source_filter=source_filter,
                    require_depth=require_depth,
                    min_depth_valid_ratio=min_depth_valid_ratio,
                    depth_box_filter=depth_box_filter,
                    depth_box_config=depth_box_config,
                    tar_member_names=file_members,
                    wilddet3d_split_group_filter=split_group_filter,
                )


def extract_geometry_batch_from_tar_sample(
    sample: TarGeometrySample | Mapping[str, Any],
    *,
    depth_box_filter: bool = True,
    depth_box_config: DepthBoxVisibilityConfig | None = None,
) -> dict[str, Any]:
    """Return model-ready geometry fields for one tar-native sample."""
    if not isinstance(sample, TarGeometrySample):
        sample = _sample_from_mapping(sample)
    ann = _read_ann_member(sample.tar_path, sample.ann_member)
    depth = None
    if depth_box_filter:
        depth = load_depth_from_ann(sample.tar_path, sample.stem, ann)
    target = extract_geometry_target_from_ann(
        ann,
        category_name=sample.category_name,
        instance_ids=sample.instance_ids,
        instance_indices=sample.instance_indices or None,
        ignore_instance_indices=sample.ignore_instance_indices or None,
        depth_data=depth if depth_box_filter else None,
        depth_box_filter=depth_box_filter,
        depth_box_config=depth_box_config,
    )
    out: dict[str, Any] = {
        "camera_intrinsics": target["camera_intrinsics"],
        "image_size": target["image_size"],
        "targets": [target],
        "geometry_loss_mask": torch.tensor([bool(target["valid"])], dtype=torch.bool),
        "category_name": sample.category_name,
        "image_uri": sample.image_uri,
        "tar_path": sample.tar_path,
        "ann_member": sample.ann_member,
    }
    return out


def is_inline_2d_only_geometry_sample(sample: Any) -> bool:
    """Return whether ``sample`` uses the compact 0-1000 2D-only schema."""

    return (
        isinstance(sample, Mapping)
        and str(sample.get("sample_format") or "") == INLINE_2D_ONLY_FORMAT
    )


def extract_geometry_batch_from_inline_2d_sample(
    sample: Mapping[str, Any],
) -> dict[str, Any]:

    if not is_inline_2d_only_geometry_sample(sample):
        raise ValueError(
            "inline 2D geometry sample must set "
            f"sample_format={INLINE_2D_ONLY_FORMAT!r}"
        )
    category_name = str(sample.get("category_name") or "").strip()
    if not category_name:
        raise ValueError("inline 2D geometry sample requires category_name")

    raw_boxes = sample.get("boxes2d_xyxy_1000")
    if not isinstance(raw_boxes, (list, tuple)) or not raw_boxes:
        raise ValueError(
            "inline 2D geometry sample requires non-empty "
            "boxes2d_xyxy_1000"
        )
    clean_boxes: list[list[int]] = []
    for box_index, raw_box in enumerate(raw_boxes):
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            raise ValueError(
                "inline 2D boxes must each contain four coordinates; "
                f"box {box_index} is {raw_box!r}"
            )
        clean_box: list[int] = []
        for value in raw_box:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(
                    "inline 2D box coordinates must be integers in [0,1000]; "
                    f"box {box_index} is {raw_box!r}"
                )
            coordinate = int(value)
            if coordinate < 0 or coordinate > 1000:
                raise ValueError(
                    "inline 2D box coordinates must be in [0,1000]; "
                    f"box {box_index} is {raw_box!r}"
                )
            clean_box.append(coordinate)
        if clean_box[2] <= clean_box[0] or clean_box[3] <= clean_box[1]:
            raise ValueError(
                "inline 2D boxes must have positive width and height; "
                f"box {box_index} is {raw_box!r}"
            )
        clean_boxes.append(clean_box)

    boxes_1000 = torch.tensor(clean_boxes, dtype=torch.long)
    boxes_pixel = boxes_1000.to(dtype=torch.float32)
    num_boxes = int(boxes_pixel.shape[0])
    canonical_size = torch.tensor([1000.0, 1000.0], dtype=torch.float32)
    missing_k = torch.full((3, 3), float("nan"), dtype=torch.float32)
    sample_id = str(sample.get("sample_id") or sample.get("frame_id") or "")
    instance_ids = sample.get("instance_ids")
    if instance_ids is None:
        instance_ids = [
            f"{sample_id or 'sample'}:{category_name}:box:{box_index}"
            for box_index in range(num_boxes)
        ]
    if not isinstance(instance_ids, (list, tuple)) or len(instance_ids) != num_boxes:
        raise ValueError(
            "inline 2D instance_ids must have the same length as boxes: "
            f"instance_ids={len(instance_ids) if isinstance(instance_ids, (list, tuple)) else 'invalid'}, "
            f"boxes={num_boxes}"
        )
    instance_ids = [str(value) for value in instance_ids]

    target: dict[str, Any] = {
        "camera_intrinsics": missing_k.clone(),
        "camera_intrinsics_valid": False,
        "image_size": canonical_size.clone(),
        "valid": True,
        "valid_3d": False,
        "gt_boxes2d_xyxy": boxes_pixel,
        # Exact source annotation retained for audits and round trips.
        "gt_boxes2d_source_xyxy_1000": boxes_1000,
        "gt_center_cam": torch.tensor(
            [[0.0, 0.0, 1.0]], dtype=torch.float32
        ).expand(num_boxes, -1).clone(),
        "gt_dims_whl": torch.ones((num_boxes, 3), dtype=torch.float32),
        "gt_euler_sincos_01": torch.tensor(
            [[0.5, 1.0, 0.5, 1.0, 0.5, 1.0]], dtype=torch.float32
        ).expand(num_boxes, -1).clone(),
        # This field is mandatory.  Omitting it defaults to all-true in the
        # matcher/loss and would incorrectly train on the placeholders above.
        "gt_3d_valid_mask": torch.zeros(num_boxes, dtype=torch.bool),
        "gt_categories": [category_name] * num_boxes,
        "gt_instance_ids": instance_ids,
        "gt_instance_indices": torch.arange(num_boxes, dtype=torch.long),
        "ignore_instance_ids": [],
        "ignore_instance_indices": [],
        "ignore_boxes2d_xyxy": torch.empty((0, 4), dtype=torch.float32),
        "source_coordinate_space": "xyxy_int_0_1000",
    }
    image_uri = str(sample.get("image_uri") or "")
    return {
        "camera_intrinsics": missing_k,
        "image_size": canonical_size,
        "targets": [target],
        "geometry_loss_mask": torch.tensor([True], dtype=torch.bool),
        "category_name": category_name,
        "image_uri": image_uri,
        "is_2d_only": True,
        # The canonical boxes must be converted to pixel space only after the
        # actual RGB and its native-resolution resize have been decoded.
        "resize_2d_targets_to_loaded_image": True,
    }


def resize_geometry_batch_to_image_size(
    geometry_batch: Mapping[str, Any],
    output_image_size: Sequence[int],
) -> dict[str, Any]:
    """Scale pixel-space geometry fields for a full-frame image resize.

    ``output_image_size`` is ``(width, height)`` after all native-resolution
    alignment and pixel-budget clamping. The actual axis-specific factors are
    applied to K and every pixel-space 2D box. Camera-frame 3D center,
    dimensions, and rotation are intentionally unchanged.

    This helper supports resize only. It must not be reused for crop, padding,
    flip, rotation, or perspective transforms.
    """

    output_size = torch.as_tensor(output_image_size, dtype=torch.float32).reshape(-1)
    if output_size.numel() != 2:
        raise ValueError(
            "output_image_size must contain exactly width and height, got "
            f"{tuple(output_size.shape)}"
        )
    output_w, output_h = [float(value) for value in output_size.tolist()]
    if (
        not bool(torch.isfinite(output_size).all())
        or output_w <= 0.0
        or output_h <= 0.0
    ):
        raise ValueError(
            f"output_image_size must be finite and positive, got {(output_w, output_h)!r}"
        )

    source_size = torch.as_tensor(
        geometry_batch.get("image_size"),
        dtype=torch.float32,
    ).reshape(-1)
    if source_size.numel() != 2:
        raise ValueError("geometry batch image_size must contain width and height")
    source_w, source_h = [float(value) for value in source_size.tolist()]
    if (
        not bool(torch.isfinite(source_size).all())
        or source_w <= 0.0
        or source_h <= 0.0
    ):
        raise ValueError(
            f"geometry batch image_size must be finite and positive, got {(source_w, source_h)!r}"
        )

    scale_x = output_w / source_w
    scale_y = output_h / source_h
    resized = dict(geometry_batch)
    resized["camera_intrinsics"] = scale_camera_intrinsics(
        geometry_batch.get("camera_intrinsics"),
        scale_x=scale_x,
        scale_y=scale_y,
    )
    resized["image_size"] = output_size

    resized_targets = []
    for target in geometry_batch.get("targets") or []:
        target_source_size = torch.as_tensor(
            target.get("image_size"),
            dtype=torch.float32,
        ).reshape(-1)
        if target_source_size.numel() != 2 or not torch.allclose(
            target_source_size,
            source_size,
            rtol=0.0,
            atol=0.0,
        ):
            raise ValueError(
                "geometry target image_size must exactly match its batch image_size"
            )
        resized_target = dict(target)
        resized_target["camera_intrinsics"] = scale_camera_intrinsics(
            target.get("camera_intrinsics"),
            scale_x=scale_x,
            scale_y=scale_y,
        )
        resized_target["image_size"] = output_size.clone()
        for key in ("gt_boxes2d_xyxy", "ignore_boxes2d_xyxy"):
            if key in target:
                resized_target[key] = _resize_xyxy_boxes(
                    target[key],
                    scale_x=scale_x,
                    scale_y=scale_y,
                )
        resized_targets.append(resized_target)
    resized["targets"] = resized_targets

    return resized


def _resize_xyxy_boxes(
    boxes_xyxy: Any,
    *,
    scale_x: float,
    scale_y: float,
) -> torch.Tensor:
    boxes = torch.as_tensor(boxes_xyxy, dtype=torch.float32).clone()
    if boxes.ndim != 2 or boxes.shape[-1] != 4:
        raise ValueError(
            f"pixel-space boxes must have shape [N,4], got {tuple(boxes.shape)}"
        )
    # Apply the affine in float64 before storing the result as float32.  A
    # float32 scale can move a box exactly on the source boundary one ULP past
    # the resized boundary (for example, 375 * float32(384 / 375) becomes
    # 384.0000305).  Such a box is geometrically valid, so the transform must
    # preserve that boundary instead of making downstream validation reject it.
    scale = boxes.new_tensor(
        [scale_x, scale_y, scale_x, scale_y], dtype=torch.float64
    )
    return (boxes.to(dtype=torch.float64) * scale).to(dtype=torch.float32)


def extract_geometry_batch_from_tar(
    tar_path: str,
    ann_member: str,
    *,
    category_name: Optional[str] = None,
    instance_ids: Optional[Iterable[str]] = None,
    instance_indices: Optional[Iterable[int]] = None,
    ignore_instance_indices: Optional[Iterable[int]] = None,
    depth_box_filter: bool = True,
    depth_box_config: DepthBoxVisibilityConfig | None = None,
) -> dict[str, Any]:
    """Return model-ready geometry fields directly from a tar annotation member."""
    tar_path = _remap_data_root(tar_path)
    ann = _read_ann_member(tar_path, ann_member)
    stem = ann_member[: -len(".ann.msgpack")]
    depth = None
    if depth_box_filter:
        depth = load_depth_from_ann(tar_path, stem, ann)
    target = extract_geometry_target_from_ann(
        ann,
        category_name=category_name,
        instance_ids=instance_ids,
        instance_indices=instance_indices,
        ignore_instance_indices=ignore_instance_indices,
        depth_data=depth if depth_box_filter else None,
        depth_box_filter=depth_box_filter,
        depth_box_config=depth_box_config,
    )
    rgb_member = _stem_to_rgb_member(stem, ann)
    out: dict[str, Any] = {
        "camera_intrinsics": target["camera_intrinsics"],
        "image_size": target["image_size"],
        "targets": [target],
        "geometry_loss_mask": torch.tensor([bool(target["valid"])], dtype=torch.bool),
        "category_name": category_name,
        "image_uri": f"tar://{tar_path}::{rgb_member}",
        "tar_path": tar_path,
        "ann_member": ann_member,
    }
    return out


def extract_geometry_target_from_ann(
    ann: Mapping[str, Any],
    *,
    category_name: Optional[str] = None,
    instance_ids: Optional[Iterable[str]] = None,
    instance_indices: Optional[Iterable[int]] = None,
    ignore_instance_indices: Optional[Iterable[int]] = None,
    depth_data: Optional[Mapping[str, Any]] = None,
    depth_box_filter: bool = False,
    depth_box_config: DepthBoxVisibilityConfig | None = None,
) -> dict[str, Any]:
    camera = ann.get("camera") or {}
    raw_k = camera.get("K")
    if raw_k is None:
        # A NaN matrix retains a fixed, collatable [3, 3] shape while making it
        # impossible for downstream code to mistake missing calibration for a
        # real pinhole camera. Camera availability is independent of whether a
        # valid camera-space 3D annotation exists; the model can supply its
        # predicted/virtual K when encoding those annotations.
        k = torch.full((3, 3), float("nan"), dtype=torch.float32)
        has_valid_camera_intrinsics = False
    else:
        k = torch.as_tensor(raw_k, dtype=torch.float32)
        if k.shape != (3, 3):
            raise ValueError(f"invalid camera K shape: {tuple(k.shape)}")
        if (
            not bool(torch.isfinite(k).all())
            or float(k[0, 0]) <= 1e-6
            or float(k[1, 1]) <= 1e-6
        ):
            raise ValueError("invalid camera K values")
        has_valid_camera_intrinsics = True

    rgb = ann.get("rgb") or {}
    image_w = int(rgb.get("width") or ann.get("width") or 0)
    image_h = int(rgb.get("height") or ann.get("height") or 0)
    if image_w <= 0 or image_h <= 0:
        raise ValueError("annotation does not contain a valid rgb/image size")

    target_ids = None
    if instance_ids is not None:
        target_ids = {str(instance_id) for instance_id in instance_ids}
    target_indices = None
    if instance_indices is not None:
        target_indices = {int(index) for index in instance_indices}
    ignore_indices = (
        {int(index) for index in ignore_instance_indices}
        if ignore_instance_indices is not None
        else set()
    )

    centers = []
    dims = []
    rotations = []
    boxes2d = []
    categories = []
    selected_instance_ids = []
    selected_instance_indices = []
    valid3d_mask = []
    ignore_boxes2d = []
    ignored_instance_ids = []
    ignored_instance_indices = []

    for instance_index, inst in enumerate(ann.get("instances") or []):
        if instance_index in ignore_indices:
            if _is_valid_2d_supervision_instance(inst):
                bbox = (
                    inst.get("bbox2d_trunc_xyxy")
                    or inst.get("bbox2d_proj_xyxy")
                )
                if bbox is not None:
                    ignore_boxes2d.append(
                        np.asarray(bbox, dtype=np.float32).reshape(-1)[:4]
                    )
                    ignored_instance_ids.append(_instance_id(inst))
                    ignored_instance_indices.append(instance_index)
            continue
        if target_indices is not None:
            if instance_index not in target_indices:
                continue
        elif not _instance_matches_target(inst, category_name, target_ids):
            continue
        if not _is_valid_2d_supervision_instance(inst):
            continue

        box3d = inst.get("box3d") or {}
        bbox = inst.get("bbox2d_trunc_xyxy") or inst.get("bbox2d_proj_xyxy")
        if bbox is None:
            continue
        bbox_arr = np.asarray(bbox, dtype=np.float32).reshape(-1)[:4]

        valid3d = _is_valid_geometry_instance(
            inst,
            ann=ann,
            depth_data=depth_data,
            depth_box_filter=depth_box_filter,
            depth_box_config=depth_box_config,
        )
        if valid3d:
            center_arr = np.asarray(box3d.get("center_m"), dtype=np.float32).reshape(-1)[:3]
            dims_whl, rot_01 = corners_to_dims_and_rotation(box3d.get("corners_cam_m"), center_arr)
        else:
            center_arr = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
            dims_whl = np.ones(3, dtype=np.float32)
            rot_01 = np.asarray([0.5, 1.0, 0.5, 1.0, 0.5, 1.0], dtype=np.float32)

        centers.append(center_arr[:3])
        dims.append(dims_whl)
        rotations.append(rot_01)
        boxes2d.append(bbox_arr)
        categories.append((inst.get("category") or {}).get("name", "object"))
        selected_instance_ids.append(_instance_id(inst))
        selected_instance_indices.append(instance_index)
        valid3d_mask.append(bool(valid3d))

    target = {
        "camera_intrinsics": k,
        "camera_intrinsics_valid": has_valid_camera_intrinsics,
        "image_size": torch.tensor([image_w, image_h], dtype=torch.float32),
        "valid": False,
        "gt_categories": categories,
        "gt_instance_ids": selected_instance_ids,
        "gt_instance_indices": selected_instance_indices,
        "ignore_instance_ids": ignored_instance_ids,
        "ignore_instance_indices": ignored_instance_indices,
        "ignore_boxes2d_xyxy": (
            torch.as_tensor(np.stack(ignore_boxes2d), dtype=torch.float32)
            if ignore_boxes2d
            else torch.empty((0, 4), dtype=torch.float32)
        ),
    }
    if not centers:
        target.update(
            {
                "gt_boxes2d_xyxy": torch.empty((0, 4), dtype=torch.float32),
                "gt_center_cam": torch.empty((0, 3), dtype=torch.float32),
                "gt_dims_whl": torch.empty((0, 3), dtype=torch.float32),
                "gt_euler_sincos_01": torch.empty((0, 6), dtype=torch.float32),
                "gt_3d_valid_mask": torch.empty((0,), dtype=torch.bool),
                "valid_3d": False,
            }
        )
        return target

    boxes2d_t = torch.as_tensor(np.stack(boxes2d), dtype=torch.float32)
    centers_t = torch.as_tensor(np.stack(centers), dtype=torch.float32)
    dims_t = torch.as_tensor(np.stack(dims), dtype=torch.float32)
    rotations_t = torch.as_tensor(np.stack(rotations), dtype=torch.float32)
    valid3d_t = torch.as_tensor(valid3d_mask, dtype=torch.bool)
    target.update(
        {
            "valid": True,
            "valid_3d": bool(valid3d_t.any().item()),
            "gt_boxes2d_xyxy": boxes2d_t,
            "gt_center_cam": centers_t,
            "gt_dims_whl": dims_t,
            "gt_euler_sincos_01": rotations_t,
            "gt_3d_valid_mask": valid3d_t,
        }
    )
    return target


def _samples_from_ann(
    tar_path: str,
    ann_member: str,
    ann: Mapping[str, Any],
    *,
    tar_handle: tarfile.TarFile | None = None,
    category_filter: Optional[set[str]] = None,
    source_filter: Optional[set[str]] = None,
    require_depth: bool = True,
    min_depth_valid_ratio: float = 0.0,
    depth_box_filter: bool = True,
    depth_box_config: DepthBoxVisibilityConfig | None = None,
    tar_member_names: set[str] | None = None,
    wilddet3d_split_group_filter: Optional[set[str]] = None,
) -> Iterator[TarGeometrySample]:
    stem = ann_member[: -len(".ann.msgpack")]
    source_key = _ann_source_key(ann, ann_member)
    if source_filter is not None and source_key not in source_filter:
        return
    wilddet3d_meta = ann.get("wilddet3d") or {}
    split_group_raw = wilddet3d_meta.get("split_group")
    split_group = (
        str(split_group_raw).strip().lower()
        if split_group_raw is not None
        else None
    )
    if (
        wilddet3d_split_group_filter is not None
        and split_group not in wilddet3d_split_group_filter
    ):
        return
    if require_depth and not _ann_has_required_depth(ann, min_depth_valid_ratio):
        return
    depth_data = None
    if depth_box_filter:
        try:
            depth_data = load_depth_from_ann(tar_path, stem, ann, tar_handle=tar_handle)
        except Exception:
            return
        if depth_data is None:
            return
    rgb_member = _stem_to_rgb_member(stem, ann, tar_member_names=tar_member_names)
    depth_member = None
    depths = ann.get("depths") or []
    if depths:
        depth_member = _depth_member_name(stem, depths[0])
    rgb = ann.get("rgb") or {}
    image_w = int(rgb.get("width") or ann.get("width") or 0)
    image_h = int(rgb.get("height") or ann.get("height") or 0)
    frame_id = str(ann.get("frame_id") or ann.get("sample_id") or stem)
    source = source_key
    split = str(ann.get("split") or "")

    by_category: dict[str, list[tuple[int, str]]] = {}
    for instance_index, inst in enumerate(ann.get("instances") or []):
        if not _is_valid_2d_supervision_instance(inst):
            continue
        category = (inst.get("category") or {}).get("name")
        if not category:
            continue
        category_name = str(category)
        if category_filter is not None and category_name.lower() not in category_filter:
            continue
        instance_id = _instance_id(inst)
        record = (instance_index, instance_id)
        by_category.setdefault(category_name, []).append(record)

    for category_name, category_records in sorted(by_category.items()):
        target_instance_ids = tuple(
            instance_id for _, instance_id in category_records
        )
        yield TarGeometrySample(
            tar_path=tar_path,
            ann_member=ann_member,
            rgb_member=rgb_member,
            stem=stem,
            category_name=category_name,
            instance_ids=target_instance_ids,
            frame_id=frame_id,
            source=source,
            split=split,
            image_width=image_w,
            image_height=image_h,
            depth_member=depth_member,
            wilddet3d_split_group=split_group,
        )


def corners_to_dims_and_rotation(
    corners_cam_m: Any,
    center_m: Any,
) -> tuple[np.ndarray, np.ndarray]:
    corners = np.asarray(corners_cam_m, dtype=np.float64).reshape(8, 3)
    _ = np.asarray(center_m, dtype=np.float64).reshape(3)

    # Omni3D/VLMDet3D box convention:
    # 0->1 is -length, 0->3 is +height, 0->4 is -width.
    length_axis = corners[0] - corners[1]
    height_axis = corners[3] - corners[0]
    width_axis = corners[0] - corners[4]
    length = np.linalg.norm(length_axis)
    height = np.linalg.norm(height_axis)
    width = np.linalg.norm(width_axis)
    dims_whl = np.asarray([width, height, length], dtype=np.float32)

    x_axis = length_axis / max(length, 1e-8)
    y_axis = height_axis / max(height, 1e-8)
    z_axis = width_axis / max(width, 1e-8)
    r_raw = np.stack([x_axis, y_axis, z_axis], axis=1)
    u, _, vt = np.linalg.svd(r_raw)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt

    pitch = np.arcsin(np.clip(-r[2, 0], -1.0, 1.0))
    yaw = np.arctan2(r[1, 0], r[0, 0])
    roll = np.arctan2(r[2, 1], r[2, 2])
    rot_01 = np.asarray(
        [
            (np.sin(roll) + 1.0) * 0.5,
            (np.cos(roll) + 1.0) * 0.5,
            (np.sin(pitch) + 1.0) * 0.5,
            (np.cos(pitch) + 1.0) * 0.5,
            (np.sin(yaw) + 1.0) * 0.5,
            (np.cos(yaw) + 1.0) * 0.5,
        ],
        dtype=np.float32,
    )
    return dims_whl, np.clip(rot_01, 0.0, 1.0)


def load_depth_from_ann(
    tar_path: str,
    stem: str,
    ann: Mapping[str, Any],
    *,
    tar_handle: tarfile.TarFile | None = None,
) -> Optional[dict[str, Any]]:
    depths = ann.get("depths") or []
    if not depths:
        return None
    meta = depths[0]
    member = _depth_member_name(stem, meta)
    payload = _read_override_bytes(member)
    if payload is None:
        payload = _read_tar_bytes(tar_path, member, tar_handle=tar_handle)
    raw = _decode_depth_payload(payload, meta)
    invalid = int(meta.get("invalid_value", 0))
    scale = float(meta.get("scale_m_per_unit", 0.01))
    valid = raw != invalid
    depth_m = raw.astype(np.float32) * scale
    return {
        "depth_m": torch.as_tensor(depth_m, dtype=torch.float32),
        "valid_mask": torch.as_tensor(valid, dtype=torch.bool),
        "meta": meta,
    }


def _is_valid_2d_supervision_instance(inst: Mapping[str, Any]) -> bool:
    quality = inst.get("quality") or {}
    supervision = inst.get("supervision") or {}
    if quality.get("ignore", False):
        return False
    if quality.get("supervise_2d") is False or supervision.get("box2d") is False:
        return False
    bbox = inst.get("bbox2d_trunc_xyxy") or inst.get("bbox2d_proj_xyxy")
    return _valid_bbox_xyxy(bbox)


def _is_valid_geometry_instance(
    inst: Mapping[str, Any],
    *,
    ann: Mapping[str, Any] | None = None,
    depth_data: Optional[Mapping[str, Any]] = None,
    depth_box_filter: bool = False,
    depth_box_config: DepthBoxVisibilityConfig | None = None,
) -> bool:
    box3d = inst.get("box3d") or {}
    if not box3d.get("valid", True):
        return False
    quality = inst.get("quality") or {}
    supervision = inst.get("supervision") or {}
    if quality.get("supervise_3d") is False or supervision.get("box3d") is False:
        return False
    if quality.get("ignore", False) or quality.get("behind_camera", False):
        return False
    center = box3d.get("center_m")
    corners = box3d.get("corners_cam_m")
    bbox = inst.get("bbox2d_trunc_xyxy") or inst.get("bbox2d_proj_xyxy")
    if center is None or corners is None or bbox is None:
        return False
    if not _valid_bbox_xyxy(bbox):
        return False
    try:
        center_arr = np.asarray(center, dtype=np.float32).reshape(-1)
    except Exception:
        return False
    if center_arr.shape[0] < 3 or not np.all(np.isfinite(center_arr[:3])) or float(center_arr[2]) <= 1e-6:
        return False
    try:
        corners_arr = np.asarray(corners, dtype=np.float32).reshape(8, 3)
    except Exception:
        return False
    if not np.all(np.isfinite(corners_arr)):
        return False
    dims = np.asarray(
        [
            np.linalg.norm(corners_arr[0] - corners_arr[4]),
            np.linalg.norm(corners_arr[3] - corners_arr[0]),
            np.linalg.norm(corners_arr[0] - corners_arr[1]),
        ],
        dtype=np.float32,
    )
    if not np.all(np.isfinite(dims)) or float(dims.min()) <= 1e-6 or float(dims.max()) > 1e4:
        return False
    if depth_box_filter:
        if ann is None or depth_data is None:
            return False
        stats = depth_box_visibility_stats(
            inst,
            ann,
            depth_data,
            config=depth_box_config,
        )
        return bool(stats["valid"])
    return True


def depth_box_visibility_stats(
    inst: Mapping[str, Any],
    ann: Mapping[str, Any],
    depth_data: Mapping[str, Any],
    *,
    config: DepthBoxVisibilityConfig | None = None,
) -> dict[str, Any]:
    """Measure whether observed depth supports this 3D box.

    The test is intentionally conservative: a box is kept only when enough
    valid depth samples from its projected 2D extent back-project inside the
    oriented 3D box, and when the projected extent is not dominated by depth
    that is clearly in front of the box.
    """
    cfg = config or DepthBoxVisibilityConfig()
    depth_m, valid_mask = _depth_arrays(depth_data)
    if depth_m.ndim != 2 or valid_mask.shape != depth_m.shape:
        return _depth_box_stats(False, "invalid_depth_shape")

    box3d = inst.get("box3d") or {}
    corners = box3d.get("corners_cam_m")
    center = box3d.get("center_m")
    bbox = inst.get("bbox2d_trunc_xyxy") or inst.get("bbox2d_proj_xyxy")
    if corners is None or center is None or bbox is None:
        return _depth_box_stats(False, "missing_box_fields")

    depth_h, depth_w = depth_m.shape
    rgb_w, rgb_h = _ann_image_size(ann, default_width=depth_w, default_height=depth_h)
    x1, y1, x2, y2 = _bbox_to_depth_window(bbox, rgb_w, rgb_h, depth_w, depth_h)
    if x2 <= x1 or y2 <= y1:
        return _depth_box_stats(False, "empty_depth_window")

    crop_depth = depth_m[y1:y2, x1:x2]
    crop_valid = valid_mask[y1:y2, x1:x2] & np.isfinite(crop_depth) & (crop_depth > 0.0)
    num_valid = int(crop_valid.sum())
    if num_valid < int(cfg.min_valid_pixels):
        return _depth_box_stats(False, "too_few_valid_depth_pixels", num_valid=num_valid)

    ys, xs = np.nonzero(crop_valid)
    if ys.size > int(cfg.max_samples) > 0:
        step = int(np.ceil(ys.size / float(cfg.max_samples)))
        ys = ys[::step]
        xs = xs[::step]
    z = crop_depth[ys, xs].astype(np.float64)
    u = (xs + x1).astype(np.float64) + 0.5
    v = (ys + y1).astype(np.float64) + 0.5

    k_depth = _depth_camera_intrinsics(ann, depth_data, depth_w, depth_h, rgb_w, rgb_h)
    if k_depth is None:
        return _depth_box_stats(False, "missing_depth_intrinsics", num_valid=num_valid)
    fx = float(k_depth[0, 0])
    fy = float(k_depth[1, 1])
    if abs(fx) < 1e-8 or abs(fy) < 1e-8:
        return _depth_box_stats(False, "invalid_depth_intrinsics", num_valid=num_valid)

    points = np.stack(
        [
            (u - float(k_depth[0, 2])) / fx * z,
            (v - float(k_depth[1, 2])) / fy * z,
            z,
        ],
        axis=1,
    )
    box_frame = _box_axes_half_extents(corners, center)
    if box_frame is None:
        return _depth_box_stats(False, "invalid_3d_box", num_valid=num_valid)
    box_center, axes, half_extents, corners_arr = box_frame
    local = (points - box_center[None, :]) @ axes
    inside = np.all(np.abs(local) <= (half_extents[None, :] + float(cfg.box_margin_m)), axis=1)
    inside_pixels = int(inside.sum())
    inside_ratio = float(inside.mean()) if inside.size else 0.0

    z_min = float(np.min(corners_arr[:, 2]))
    front = points[:, 2] < (z_min - float(cfg.front_margin_m))
    front_ratio = float(front.mean()) if front.size else 0.0

    keep = (
        inside_pixels >= int(cfg.min_inside_pixels)
        and inside_ratio >= float(cfg.min_inside_ratio)
        and front_ratio <= float(cfg.max_front_ratio)
    )
    reason = "ok" if keep else "depth_box_mismatch"
    return _depth_box_stats(
        keep,
        reason,
        num_valid=num_valid,
        sampled_pixels=int(points.shape[0]),
        inside_pixels=inside_pixels,
        inside_ratio=inside_ratio,
        front_ratio=front_ratio,
        z_min=z_min,
        z_max=float(np.max(corners_arr[:, 2])),
    )


def extract_instance_depth_masks_from_ann(
    ann: Mapping[str, Any],
    depth_data: Mapping[str, Any],
    *,
    category_name: Optional[str] = None,
    instance_ids: Optional[Iterable[str]] = None,
    config: InstanceDepthMaskConfig | None = None,
) -> dict[str, Any]:
    """Extract per-instance depth masks using 2D boxes, 3D boxes, and z-depth.

    Masks are returned in depth-map pixel coordinates. If the stored depth
    resolution differs from RGB, callers should resize the output map with
    nearest-neighbor interpolation for RGB visualization.
    """
    cfg = config or InstanceDepthMaskConfig()
    depth_m, valid_mask = _depth_arrays(depth_data)
    if depth_m.ndim != 2 or valid_mask.shape != depth_m.shape:
        raise ValueError(f"invalid depth shapes: depth={depth_m.shape}, valid={valid_mask.shape}")

    depth_h, depth_w = depth_m.shape
    rgb_w, rgb_h = _ann_image_size(ann, default_width=depth_w, default_height=depth_h)
    k_depth = _depth_camera_intrinsics(ann, depth_data, depth_w, depth_h, rgb_w, rgb_h)
    if k_depth is None:
        raise ValueError("missing valid depth camera intrinsics")
    fx = float(k_depth[0, 0])
    fy = float(k_depth[1, 1])
    if abs(fx) < 1e-8 or abs(fy) < 1e-8:
        raise ValueError("invalid depth camera intrinsics")

    target_ids = {str(instance_id) for instance_id in instance_ids} if instance_ids is not None else None
    instance_map = np.zeros((depth_h, depth_w), dtype=np.int32)
    score_map = np.full((depth_h, depth_w), np.inf, dtype=np.float32)
    records: list[dict[str, Any]] = []

    for inst in ann.get("instances") or []:
        if not _is_valid_geometry_instance(inst, depth_box_filter=False):
            continue
        if not _instance_matches_target(inst, category_name, target_ids):
            continue
        record = _instance_depth_mask(
            inst,
            ann,
            depth_m,
            valid_mask,
            k_depth,
            depth_data.get("meta") if isinstance(depth_data, Mapping) else None,
            rgb_w,
            rgb_h,
            config=cfg,
            instance_index=len(records) + 1,
        )
        if record is None:
            continue
        mask = record["mask"]
        if bool(cfg.resolve_overlaps):
            score = record.pop("_overlap_score")
            update = mask & (score < score_map)
            instance_map[update] = int(record["instance_index"])
            score_map[update] = score[update]
        else:
            instance_map[mask] = int(record["instance_index"])
            record.pop("_overlap_score", None)
        records.append(record)

    overlap_pixels = int(sum(int(record["mask"].sum()) for record in records) - int(np.count_nonzero(instance_map)))
    return {
        "instance_map": instance_map,
        "instances": records,
        "depth_size": (depth_w, depth_h),
        "image_size": (rgb_w, rgb_h),
        "overlap_pixels": max(0, overlap_pixels),
    }


def _instance_depth_mask(
    inst: Mapping[str, Any],
    ann: Mapping[str, Any],
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    k_depth: np.ndarray,
    depth_meta: Any,
    rgb_w: int,
    rgb_h: int,
    *,
    config: InstanceDepthMaskConfig,
    instance_index: int,
) -> dict[str, Any] | None:
    box3d = inst.get("box3d") or {}
    bbox = inst.get("bbox2d_trunc_xyxy") or inst.get("bbox2d_proj_xyxy")
    depth_h, depth_w = depth_m.shape
    x1, y1, x2, y2 = _bbox_to_depth_window(bbox, rgb_w, rgb_h, depth_w, depth_h)
    crop_depth = depth_m[y1:y2, x1:x2]
    crop_valid = valid_mask[y1:y2, x1:x2] & np.isfinite(crop_depth) & (crop_depth > 0.0)
    ys, xs = np.nonzero(crop_valid)
    if ys.size == 0:
        return None

    box_frame = _box_axes_half_extents(box3d.get("corners_cam_m"), box3d.get("center_m"))
    if box_frame is None:
        return None
    box_center, axes, half_extents, corners_arr = box_frame
    margin = float(config.box_margin_m)
    expanded_half = half_extents + margin
    mask = np.zeros((depth_h, depth_w), dtype=np.bool_)
    score = np.full((depth_h, depth_w), np.inf, dtype=np.float32)
    chunk = max(1, int(config.chunk_pixels))
    fx = float(k_depth[0, 0])
    fy = float(k_depth[1, 1])
    cx = float(k_depth[0, 2])
    cy = float(k_depth[1, 2])

    for start in range(0, ys.size, chunk):
        stop = min(start + chunk, ys.size)
        ys_c = ys[start:stop]
        xs_c = xs[start:stop]
        z = crop_depth[ys_c, xs_c].astype(np.float64, copy=False)
        u = (xs_c + x1).astype(np.float64) + 0.5
        v = (ys_c + y1).astype(np.float64) + 0.5
        points = np.stack(((u - cx) / fx * z, (v - cy) / fy * z, z), axis=1)
        local = (points - box_center[None, :]) @ axes
        inside = np.all(np.abs(local) <= expanded_half[None, :], axis=1)
        if not np.any(inside):
            continue
        yy = ys_c[inside] + y1
        xx = xs_c[inside] + x1
        mask[yy, xx] = True
        normalized = local[inside] / np.maximum(expanded_half[None, :], 1e-6)
        score[yy, xx] = np.linalg.norm(normalized, axis=1).astype(np.float32, copy=False)

    raw_mask_pixels = int(mask.sum())
    refine_stats: dict[str, Any] = {"depth_edge_refined": False}
    if bool(config.refine_depth_edges) and raw_mask_pixels > 0:
        mask, score, refine_stats = _refine_mask_with_depth_edges(
            mask,
            score,
            depth_m,
            valid_mask,
            x1,
            y1,
            x2,
            y2,
            corners_arr,
            config=config,
        )

    mask_pixels = int(mask.sum())
    if mask_pixels < int(config.min_mask_pixels):
        return None

    depth_values = depth_m[mask]
    bbox_arr = np.asarray(bbox, dtype=np.float64).reshape(-1)[:4]
    category = str((inst.get("category") or {}).get("name") or "object")
    return {
        "instance_index": int(instance_index),
        "instance_id": _instance_id(inst),
        "category_name": category,
        "bbox2d_xyxy": bbox_arr.astype(float).tolist(),
        "bbox_depth_xyxy": [int(x1), int(y1), int(x2), int(y2)],
        "center_m": np.asarray(box3d.get("center_m"), dtype=np.float64).reshape(3).astype(float).tolist(),
        "mask": mask,
        "_overlap_score": score,
        "mask_pixels": mask_pixels,
        "mask_pixels_before_refine": raw_mask_pixels,
        "bbox_valid_depth_pixels": int(crop_valid.sum()),
        "mask_to_bbox_valid_ratio": float(mask_pixels / max(int(crop_valid.sum()), 1)),
        "depth_p10_m": float(np.percentile(depth_values, 10)),
        "depth_p50_m": float(np.percentile(depth_values, 50)),
        "depth_p90_m": float(np.percentile(depth_values, 90)),
        "refine": refine_stats,
        "visibility": depth_box_visibility_stats(
            inst,
            ann,
            {"depth_m": depth_m, "valid_mask": valid_mask, "meta": depth_meta},
        ),
    }


def _refine_mask_with_depth_edges(
    mask: np.ndarray,
    score: np.ndarray,
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    corners_arr: np.ndarray,
    *,
    config: InstanceDepthMaskConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    try:
        from scipy import ndimage
    except Exception:
        return mask, score, {"depth_edge_refined": False, "reason": "scipy_unavailable"}

    crop_mask = mask[y1:y2, x1:x2]
    raw_pixels = int(crop_mask.sum())
    if raw_pixels <= 0:
        return mask, score, {"depth_edge_refined": False, "reason": "empty_seed"}

    crop_depth = depth_m[y1:y2, x1:x2]
    crop_valid = valid_mask[y1:y2, x1:x2] & np.isfinite(crop_depth) & (crop_depth > 0.0)
    if not np.any(crop_valid):
        return mask, score, {"depth_edge_refined": False, "reason": "no_valid_depth"}

    seed_values = crop_depth[crop_mask & crop_valid]
    if seed_values.size == 0:
        return mask, score, {"depth_edge_refined": False, "reason": "no_valid_seed_depth"}
    seed_median = float(np.median(seed_values))
    depth_tol = max(
        float(config.depth_refine_abs_margin_m),
        float(config.depth_refine_rel_margin) * max(seed_median, 1e-3),
    )

    front_q = float(np.clip(config.depth_refine_front_quantile, 0.0, 100.0))
    front_limit = float(np.percentile(seed_values, front_q)) + depth_tol
    core_seed = crop_mask & crop_valid & (crop_depth <= front_limit)
    if int(core_seed.sum()) < int(config.depth_refine_min_seed_pixels):
        core_seed = crop_mask & crop_valid

    z_min = float(np.min(corners_arr[:, 2]))
    z_max = float(np.max(corners_arr[:, 2]))
    seed_lo = float(np.percentile(seed_values, 5)) - depth_tol
    seed_hi = float(np.percentile(seed_values, 95)) + depth_tol
    candidate = (
        crop_valid
        & (crop_depth >= max(0.0, z_min - float(config.box_margin_m)))
        & (crop_depth <= z_max + float(config.box_margin_m))
        & (crop_depth >= seed_lo)
        & (crop_depth <= seed_hi)
    )

    depth_edges = _depth_edge_pixels(
        crop_depth,
        crop_valid,
        abs_threshold_m=float(config.depth_edge_abs_threshold_m),
        rel_threshold=float(config.depth_edge_rel_threshold),
    )
    candidate_no_edges = candidate & ~depth_edges
    if not np.any(candidate_no_edges):
        return mask, score, {"depth_edge_refined": False, "reason": "empty_candidate_after_edges"}

    structure = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    labels, num_labels = ndimage.label(candidate_no_edges, structure=structure)
    if num_labels <= 0:
        return mask, score, {"depth_edge_refined": False, "reason": "no_components"}

    keep_labels = np.unique(labels[core_seed & candidate_no_edges])
    keep_labels = keep_labels[keep_labels > 0]
    if keep_labels.size == 0:
        keep_labels = np.unique(labels[(crop_mask & crop_valid) & candidate_no_edges])
        keep_labels = keep_labels[keep_labels > 0]
    if keep_labels.size == 0:
        return mask, score, {"depth_edge_refined": False, "reason": "seed_removed_by_edges"}

    refined_crop = np.isin(labels, keep_labels)
    if bool(config.depth_refine_fill_holes) and bool(config.depth_refine_expand):
        refined_crop = ndimage.binary_fill_holes(refined_crop) & candidate
    if not bool(config.depth_refine_expand):
        refined_crop &= crop_mask

    refined_pixels = int(refined_crop.sum())
    min_keep = max(
        int(config.min_mask_pixels),
        int(round(raw_pixels * float(config.depth_refine_min_keep_ratio))),
    )
    if refined_pixels < min_keep:
        return mask, score, {
            "depth_edge_refined": False,
            "reason": "refine_too_small",
            "raw_pixels": raw_pixels,
            "refined_pixels": refined_pixels,
            "min_keep_pixels": min_keep,
        }

    out_mask = mask.copy()
    out_score = score.copy()
    out_mask[y1:y2, x1:x2] = refined_crop
    removed_crop = crop_mask & ~refined_crop
    added_crop = refined_crop & ~crop_mask
    score_crop = out_score[y1:y2, x1:x2]
    score_crop[removed_crop] = np.inf
    if np.any(added_crop):
        added_score = np.abs(crop_depth[added_crop] - seed_median) / max(depth_tol, 1e-6) + 0.5
        score_crop[added_crop] = added_score.astype(np.float32, copy=False)

    return out_mask, out_score, {
        "depth_edge_refined": True,
        "raw_pixels": raw_pixels,
        "refined_pixels": refined_pixels,
        "removed_pixels": int(removed_crop.sum()),
        "added_pixels": int(added_crop.sum()),
        "num_components": int(num_labels),
        "kept_components": int(keep_labels.size),
        "seed_median_depth_m": seed_median,
        "depth_tolerance_m": float(depth_tol),
    }


def _depth_edge_pixels(
    depth_m: np.ndarray,
    valid_mask: np.ndarray,
    *,
    abs_threshold_m: float,
    rel_threshold: float,
) -> np.ndarray:
    edges = np.zeros(depth_m.shape, dtype=np.bool_)
    if depth_m.size == 0:
        return edges
    abs_thr = max(float(abs_threshold_m), 0.0)
    rel_thr = max(float(rel_threshold), 0.0)

    if depth_m.shape[1] > 1:
        left = depth_m[:, :-1]
        right = depth_m[:, 1:]
        valid = valid_mask[:, :-1] & valid_mask[:, 1:]
        thr = np.maximum(abs_thr, rel_thr * np.minimum(left, right))
        jump = valid & (np.abs(right - left) > thr)
        edges[:, :-1] |= jump
        edges[:, 1:] |= jump

    if depth_m.shape[0] > 1:
        top = depth_m[:-1, :]
        bottom = depth_m[1:, :]
        valid = valid_mask[:-1, :] & valid_mask[1:, :]
        thr = np.maximum(abs_thr, rel_thr * np.minimum(top, bottom))
        jump = valid & (np.abs(bottom - top) > thr)
        edges[:-1, :] |= jump
        edges[1:, :] |= jump

    return edges


def _depth_box_stats(valid: bool, reason: str, **kwargs: Any) -> dict[str, Any]:
    stats = {"valid": bool(valid), "reason": reason}
    stats.update(kwargs)
    return stats


def _depth_arrays(depth_data: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    depth = depth_data.get("depth_m")
    valid = depth_data.get("valid_mask")
    if isinstance(depth, torch.Tensor):
        depth_arr = depth.detach().cpu().numpy()
    else:
        depth_arr = np.asarray(depth)
    if valid is None:
        valid_arr = np.isfinite(depth_arr) & (depth_arr > 0)
    elif isinstance(valid, torch.Tensor):
        valid_arr = valid.detach().cpu().numpy().astype(np.bool_, copy=False)
    else:
        valid_arr = np.asarray(valid, dtype=np.bool_)
    return depth_arr.astype(np.float32, copy=False), valid_arr


def _ann_image_size(
    ann: Mapping[str, Any],
    *,
    default_width: int,
    default_height: int,
) -> tuple[int, int]:
    rgb = ann.get("rgb") or {}
    width = int(rgb.get("width") or ann.get("width") or default_width)
    height = int(rgb.get("height") or ann.get("height") or default_height)
    return max(width, 1), max(height, 1)


def _bbox_to_depth_window(
    bbox: Any,
    rgb_w: int,
    rgb_h: int,
    depth_w: int,
    depth_h: int,
) -> tuple[int, int, int, int]:
    box = np.asarray(bbox, dtype=np.float64).reshape(-1)[:4]
    sx = float(depth_w) / max(float(rgb_w), 1.0)
    sy = float(depth_h) / max(float(rgb_h), 1.0)
    x1 = int(np.floor(box[0] * sx))
    y1 = int(np.floor(box[1] * sy))
    x2 = int(np.ceil(box[2] * sx))
    y2 = int(np.ceil(box[3] * sy))
    x1 = max(0, min(depth_w - 1, x1))
    y1 = max(0, min(depth_h - 1, y1))
    x2 = max(x1 + 1, min(depth_w, x2))
    y2 = max(y1 + 1, min(depth_h, y2))
    return x1, y1, x2, y2


def _depth_camera_intrinsics(
    ann: Mapping[str, Any],
    depth_data: Mapping[str, Any],
    depth_w: int,
    depth_h: int,
    rgb_w: int,
    rgb_h: int,
) -> np.ndarray | None:
    meta = depth_data.get("meta") or ((ann.get("depths") or [{}])[0])
    k = meta.get("K") if isinstance(meta, Mapping) else None
    if k is not None:
        k_arr = np.asarray(k, dtype=np.float64)
        if k_arr.shape == (3, 3) and np.all(np.isfinite(k_arr)):
            return k_arr
    camera = ann.get("camera") or {}
    k = camera.get("K")
    if k is None:
        return None
    k_arr = np.asarray(k, dtype=np.float64)
    if k_arr.shape != (3, 3) or not np.all(np.isfinite(k_arr)):
        return None
    out = k_arr.copy()
    sx = float(depth_w) / max(float(rgb_w), 1.0)
    sy = float(depth_h) / max(float(rgb_h), 1.0)
    out[0, 0] *= sx
    out[0, 2] *= sx
    out[1, 1] *= sy
    out[1, 2] *= sy
    return out


def _box_axes_half_extents(
    corners_cam_m: Any,
    center_m: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    try:
        corners = np.asarray(corners_cam_m, dtype=np.float64).reshape(8, 3)
        center = np.asarray(center_m, dtype=np.float64).reshape(3)
    except Exception:
        return None

    length_axis = corners[0] - corners[1]
    height_axis = corners[3] - corners[0]
    width_axis = corners[0] - corners[4]
    length = float(np.linalg.norm(length_axis))
    height = float(np.linalg.norm(height_axis))
    width = float(np.linalg.norm(width_axis))
    if min(width, height, length) <= 1e-8:
        return None
    axes = np.stack(
        [
            width_axis / width,
            height_axis / height,
            length_axis / length,
        ],
        axis=1,
    )
    half_extents = np.asarray([width, height, length], dtype=np.float64) * 0.5
    return center, axes, half_extents, corners


def _valid_bbox_xyxy(bbox: Any) -> bool:
    arr = np.asarray(bbox, dtype=np.float32).reshape(-1)
    if arr.shape[0] < 4 or not np.all(np.isfinite(arr[:4])):
        return False
    x1, y1, x2, y2 = arr[:4]
    return bool(x2 > x1 and y2 > y1)


def _ann_source_key(ann: Mapping[str, Any], ann_member: str) -> str:
    source = str(ann.get("source") or "").lower()
    if source:
        return source
    parts = ann_member.lower().split("/")
    if len(parts) >= 2 and parts[0] == "omni3d":
        return parts[1]
    rgb_path = str((ann.get("rgb") or {}).get("path") or "").lower()
    if "kitti" in rgb_path:
        return "kitti"
    if "nuscenes" in rgb_path:
        return "nuscenes"
    return ""


def _ann_has_required_depth(
    ann: Mapping[str, Any],
    min_depth_valid_ratio: float,
) -> bool:
    depths = ann.get("depths") or []
    if not depths:
        return False
    meta = depths[0]
    if "width" not in meta or "height" not in meta:
        return False
    if min_depth_valid_ratio <= 0:
        return True
    loss_mask = meta.get("loss_mask") or {}
    valid_ratio = loss_mask.get("valid_ratio")
    if valid_ratio is None:
        return True
    return float(valid_ratio) >= float(min_depth_valid_ratio)


def _instance_matches_target(
    inst: Mapping[str, Any],
    category_name: Optional[str],
    target_ids: Optional[set[str]],
) -> bool:
    if target_ids:
        return _instance_id(inst) in target_ids
    if category_name is None:
        return True
    category = (inst.get("category") or {}).get("name")
    return str(category).lower() == str(category_name).lower()


def _instance_id(inst: Mapping[str, Any]) -> str:
    for key in ("instance_id", "id", "annotation_id", "ann_id"):
        value = inst.get(key)
        if value is not None:
            return str(value)
    category = (inst.get("category") or {}).get("name", "object")
    box3d = inst.get("box3d") or {}
    center = box3d.get("center_m") or []
    return f"{category}:{','.join(str(x) for x in center[:3])}"


def _parse_tar_uri(path: str) -> tuple[str, str]:
    if not path.startswith("tar://"):
        raise ValueError(f"expected tar:// URI, got {path!r}")
    body = path[len("tar://") :]
    tar_path, member = body.split("::", 1)
    return _remap_data_root(tar_path), member


def _rgb_member_to_stem(member: str) -> str:
    for suffix in (".rgb.jpg", ".rgb.jpeg", ".rgb.png"):
        if member.endswith(suffix):
            return member[: -len(suffix)]
    raise ValueError(f"cannot derive annotation stem from rgb member {member!r}")


def _stem_to_rgb_member(
    stem: str,
    ann: Mapping[str, Any],
    *,
    tar_member_names: set[str] | None = None,
) -> str:
    candidates = [stem + suffix for suffix in (".rgb.jpg", ".rgb.jpeg", ".rgb.png")]
    if tar_member_names is not None:
        for member in candidates:
            if member in tar_member_names:
                return member

    rgb = ann.get("rgb") or {}
    for key in ("path", "file_name", "uri"):
        value = rgb.get(key)
        if not isinstance(value, str):
            continue
        lower = value.lower()
        if lower.endswith(".png"):
            return stem + ".rgb.png"
        if lower.endswith(".jpeg"):
            return stem + ".rgb.jpeg"
        if lower.endswith(".jpg"):
            return stem + ".rgb.jpg"

    return stem + ".rgb.jpg"


def _sample_from_mapping(sample: Mapping[str, Any]) -> TarGeometrySample:
    return TarGeometrySample(
        tar_path=_remap_data_root(str(sample["tar_path"])),
        ann_member=str(sample["ann_member"]),
        rgb_member=str(sample["rgb_member"]),
        stem=str(sample.get("stem") or str(sample["ann_member"])[: -len(".ann.msgpack")]),
        category_name=str(sample["category_name"]),
        instance_ids=tuple(str(x) for x in sample.get("instance_ids", ())),
        frame_id=str(sample.get("frame_id") or ""),
        source=str(sample.get("source") or ""),
        split=str(sample.get("split") or ""),
        image_width=int(sample.get("image_width") or 0),
        image_height=int(sample.get("image_height") or 0),
        depth_member=sample.get("depth_member"),
        instance_indices=tuple(
            int(x) for x in sample.get("instance_indices", ())
        ),
        ignore_instance_ids=tuple(
            str(x) for x in sample.get("ignore_instance_ids", ())
        ),
        ignore_instance_indices=tuple(
            int(x) for x in sample.get("ignore_instance_indices", ())
        ),
        wilddet3d_split_group=sample.get("wilddet3d_split_group"),
    )


def _read_ann_member(tar_path: str, member: str) -> dict[str, Any]:
    payload = _read_override_bytes(member)
    if payload is None:
        payload = _read_tar_bytes(tar_path, member)
    return msgpack.unpackb(payload, raw=False)


def _read_tar_bytes(
    tar_path: str,
    member: str,
    *,
    tar_handle: tarfile.TarFile | None = None,
) -> bytes:
    if tar_handle is not None:
        extracted = tar_handle.extractfile(member)
        if extracted is None:
            raise FileNotFoundError(f"missing tar member {member!r} in {tar_path!r}")
        return extracted.read()
    return read_tar_member_bytes(tar_path, member)


def _read_override_bytes(member: str) -> bytes | None:
    root = os.environ.get(DEPTH_OVERRIDE_ROOT_ENV)
    if not root:
        return None
    path = Path(root) / member
    if not path.exists():
        return None
    return path.read_bytes()


def _depth_member_name(stem: str, meta: Mapping[str, Any]) -> str:
    for key in ("path", "file_name", "uri"):
        value = meta.get(key)
        if isinstance(value, str) and value:
            return value
    if meta.get("encoding") == "png_u16":
        return stem + ".depth_gt.u16.png"
    return stem + ".depth_gt.u16"


def _decode_depth_payload(payload: bytes, meta: Mapping[str, Any]) -> np.ndarray:
    width = int(meta["width"])
    height = int(meta["height"])
    encoding = str(meta.get("encoding") or "raw_u16_le_mm")
    if encoding == "png_u16":
        image = Image.open(io.BytesIO(payload))
        raw = np.asarray(image)
        return raw.astype(np.uint16, copy=False).reshape(height, width)
    if encoding == "raw_u16_le_mm":
        return np.frombuffer(payload, dtype="<u2").reshape(height, width)
    raise ValueError(f"unsupported depth encoding {encoding!r}")


def _remap_data_root(path: str) -> str:
    default_root = Path(__file__).resolve().parents[2].parent / "data" / "ug3d_omni3d_final"
    data_root = os.environ.get("GROUNDING3D_DATA_ROOT", str(default_root.resolve()))
    legacy_root = os.environ.get("GROUNDING3D_LEGACY_DATA_ROOT", "").rstrip("/")
    if legacy_root and (path == legacy_root or path.startswith(legacy_root + "/")):
        return data_root.rstrip("/") + path[len(legacy_root) :]
    return path
