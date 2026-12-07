# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Direct 3D regression coding around one-stage 2D point references.

The internal rotation code is the continuous 6D representation formed from
the first two rows of a rotation matrix. Dataset annotations and the official
evaluation schema use Euler sine/cosine values only at their boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from .config import WorldGround3DGeometryConfig
from .utils import (
    box_cxcywh_to_xyxy,
    box_xyxy_to_cxcywh,
    denormalize_xyxy_boxes,
    normalize_image_size,
    normalize_xyxy_boxes,
)


@dataclass(frozen=True)
class Box3DCoderConfig:
    center_offset_asinh_scale: float = 0.25
    center_offset_asinh_clamp: float = 6.0
    depth_scale: float = 2.0
    virtual_focal: float = 900.0
    dim_scale: float = 2.0

    @classmethod
    def from_config(
        cls,
        config: WorldGround3DGeometryConfig | Mapping[str, Any] | None,
    ) -> "Box3DCoderConfig":
        if isinstance(config, WorldGround3DGeometryConfig):
            return cls(
                center_offset_asinh_scale=float(config.center_offset_asinh_scale),
                center_offset_asinh_clamp=float(config.center_offset_asinh_clamp),
                depth_scale=float(config.depth_scale),
                virtual_focal=float(config.virtual_focal),
                dim_scale=float(config.dim_scale),
            )
        if config is None:
            return cls()
        values = {}
        for key in (
            "virtual_focal",
            "center_offset_asinh_scale",
            "center_offset_asinh_clamp",
            "depth_scale",
            "dim_scale",
        ):
            if key in config and config[key] is not None:
                values[key] = float(config[key])
        return cls(**values)

    def __post_init__(self) -> None:
        for name in (
            "center_offset_asinh_scale",
            "center_offset_asinh_clamp",
            "depth_scale",
            "virtual_focal",
            "dim_scale",
        ):
            value = float(getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"Box3DCoderConfig.{name} must be > 0")


class Box3DCoder:
    def __init__(self, config: WorldGround3DGeometryConfig | Mapping[str, Any] | None = None) -> None:
        self.config = Box3DCoderConfig.from_config(config)

    @property
    def center_offset_asinh_scale(self) -> float:
        return float(self.config.center_offset_asinh_scale)

    @property
    def center_offset_asinh_clamp(self) -> float:
        return float(self.config.center_offset_asinh_clamp)

    @property
    def depth_scale(self) -> float:
        return float(self.config.depth_scale)

    @property
    def dim_scale(self) -> float:
        return float(self.config.dim_scale)

    def encode(
        self,
        gt_center_cam: torch.Tensor,
        gt_dims_whl: torch.Tensor,
        gt_euler_sincos_01: torch.Tensor,
        camera_intrinsics: torch.Tensor,
        *,
        reference_points: torch.Tensor,
        image_size: torch.Tensor | Sequence[float],
    ) -> torch.Tensor:
        _validate_point_references(reference_points, name="reference_points")
        if gt_center_cam.shape[-1] != 3 or gt_dims_whl.shape[-1] != 3:
            raise ValueError("3D centers and dimensions must end with 3 values")
        if gt_euler_sincos_01.shape[-1] != 6:
            raise ValueError("rotation_sincos must end with 6 values")
        proj_center = project_3d_points(gt_center_cam, camera_intrinsics)
        anchor_pixel = denormalize_reference_points(
            reference_points.to(device=proj_center.device, dtype=proj_center.dtype),
            image_size,
        )
        delta_scale = normalize_delta_scale(
            image_size,
            device=proj_center.device,
            dtype=proj_center.dtype,
        )
        while delta_scale.ndim < proj_center.ndim:
            delta_scale = delta_scale.unsqueeze(-2)
        delta_norm = (proj_center - anchor_pixel) / delta_scale
        delta_2d = encode_center_offset_asinh(
            delta_norm,
            scale=self.center_offset_asinh_scale,
        )
        depth = gt_center_cam[..., 2:3]
        depth = depth / self.metric_depth_factor(camera_intrinsics, depth)
        log_depth = torch.log(depth.clamp_min(1e-6)) * self.depth_scale
        log_dims = torch.log(gt_dims_whl.clamp_min(1e-6)) * self.dim_scale
        rotation_matrix = sincos_01_to_rotation_matrix(gt_euler_sincos_01)
        rotation_6d = rotation_matrix_to_6d(rotation_matrix)
        return torch.cat(
            [delta_2d, log_depth, log_dims, rotation_6d],
            dim=-1,
        )

    def decode(
        self,
        pred_box2d: torch.Tensor,
        pred_reg3d: torch.Tensor,
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor | Sequence[Sequence[float]] | Sequence[float],
        reference_points: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if pred_box2d.ndim != 3 or pred_box2d.shape[-1] != 4:
            raise ValueError(
                "pred_box2d must have shape [B,Q,4], got "
                f"{tuple(pred_box2d.shape)}"
            )
        if pred_reg3d.ndim != 3 or pred_reg3d.shape[-1] != 12:
            raise ValueError(
                "pred_reg3d must have shape [B,Q,12], got "
                f"{tuple(pred_reg3d.shape)}"
            )
        if pred_reg3d.shape[:2] != pred_box2d.shape[:2]:
            raise ValueError("pred_box2d and pred_reg3d batch/query shapes must match")
        _validate_point_references(reference_points, name="reference_points")
        batch_size = int(pred_box2d.shape[0])
        image_size_t = normalize_image_size(
            image_size,
            batch_size=batch_size,
            device=pred_box2d.device,
            dtype=pred_box2d.dtype,
        )
        pred_xyxy_norm = box_cxcywh_to_xyxy(pred_box2d).clamp(0.0, 1.0)
        pred_xyxy_pixel = denormalize_xyxy_boxes(pred_xyxy_norm, image_size_t)
        reference_points = reference_points.to(device=pred_reg3d.device, dtype=pred_reg3d.dtype)
        while reference_points.ndim < pred_reg3d.ndim:
            reference_points = reference_points.unsqueeze(0)
        reference_points = reference_points.expand(*pred_reg3d.shape[:-1], 2)
        anchor_pixel = denormalize_reference_points(reference_points, image_size_t)

        delta_scale = normalize_delta_scale(
            image_size_t,
            device=pred_reg3d.device,
            dtype=pred_reg3d.dtype,
        )
        while delta_scale.ndim < pred_reg3d[..., 0:2].ndim:
            delta_scale = delta_scale.unsqueeze(-2)
        delta_norm = decode_center_offset_asinh(
            pred_reg3d[..., 0:2],
            scale=self.center_offset_asinh_scale,
            clamp=self.center_offset_asinh_clamp,
        )
        delta_2d = delta_norm * delta_scale
        proj_center = anchor_pixel + delta_2d
        depth = torch.exp((pred_reg3d[..., 2:3] / self.depth_scale).clamp(-20.0, 20.0))
        depth = depth * self.metric_depth_factor(camera_intrinsics, depth)
        center_cam = unproject_2d_points(proj_center, depth, camera_intrinsics)
        dims_whl = torch.exp((pred_reg3d[..., 3:6] / self.dim_scale).clamp(-10.0, 10.0))
        rotation_6d = pred_reg3d[..., 6:12].float()
        rotation_matrix = rotation_6d_to_matrix(rotation_6d)
        # Keep the official evaluator/JSON schema at the public boundary.
        # Training and decoding never round-trip through Euler angles.
        rotation_sincos = rotation_matrix_to_sincos_01(rotation_matrix)
        compact = torch.cat([center_cam, dims_whl, rotation_sincos], dim=-1)
        return {
            "center_cam": center_cam,
            "dimensions": dims_whl,
            "rotation_sincos": rotation_sincos,
            "rotation_6d": rotation_6d,
            "rotation_matrix": rotation_matrix,
            "compact": compact,
            "box2d_xyxy_pixel": pred_xyxy_pixel,
            "anchor_points_xy_pixel": anchor_pixel,
        }

    def metric_depth_factor(self, camera_intrinsics, depth):
        """metric Z = virtual Z * sqrt(fx*fy) / virtual_focal."""
        k = camera_intrinsics.to(device=depth.device, dtype=depth.dtype)
        focal = (k[..., 0, 0] * k[..., 1, 1]).clamp_min(1e-12).sqrt()
        while focal.ndim < depth.ndim:
            focal = focal.unsqueeze(-1)
        return focal / self.config.virtual_focal

    def normalize_target_box2d(
        self,
        target: Mapping[str, torch.Tensor],
        image_size: torch.Tensor,
    ) -> torch.Tensor:
        if "boxes2d_cxcywh" in target:
            return target["boxes2d_cxcywh"]
        if "gt_boxes2d_cxcywh" in target:
            return target["gt_boxes2d_cxcywh"]
        boxes_xyxy = target.get("boxes2d_xyxy")
        if boxes_xyxy is None:
            boxes_xyxy = target.get("gt_boxes2d_xyxy")
        if boxes_xyxy is None:
            raise KeyError("target must contain boxes2d_cxcywh or boxes2d_xyxy")
        boxes_norm = normalize_xyxy_boxes(boxes_xyxy, image_size)
        return box_xyxy_to_cxcywh(boxes_norm).clamp(0.0, 1.0)

    def target_reg3d(
        self,
        target: Mapping[str, torch.Tensor],
        camera_intrinsics: torch.Tensor,
        *,
        reference_points: torch.Tensor,
        image_size: torch.Tensor | Sequence[float],
        indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _validate_point_references(reference_points, name="reference_points")
        center_cam = target.get("center_cam")
        if center_cam is None:
            center_cam = target.get("gt_center_cam")
        dims_whl = target.get("dimensions")
        if dims_whl is None:
            dims_whl = target.get("gt_dims_whl")
        rotation = target.get("rotation_sincos")
        if rotation is None:
            rotation = target.get("gt_euler_sincos_01")
        if center_cam is None or dims_whl is None or rotation is None:
            raise KeyError("target is missing fields needed to encode reg3d targets")
        if indices is not None:
            center_cam = _select_target_rows(center_cam, indices)
            dims_whl = _select_target_rows(dims_whl, indices)
            rotation = _select_target_rows(rotation, indices)
        device = reference_points.device
        dtype = torch.float32
        center_cam = center_cam.to(device=device, dtype=dtype)
        dims_whl = dims_whl.to(device=device, dtype=dtype)
        rotation = rotation.to(device=device, dtype=dtype)
        camera_intrinsics = camera_intrinsics.to(device=device, dtype=dtype)
        reference_points = reference_points.to(device=device, dtype=dtype)
        return self.encode(
            center_cam,
            dims_whl,
            rotation,
            camera_intrinsics,
            reference_points=reference_points,
            image_size=image_size,
        )


def project_3d_points(points_cam: torch.Tensor, camera_intrinsics: torch.Tensor) -> torch.Tensor:
    k = _broadcast_camera(camera_intrinsics, points_cam)
    z = points_cam[..., 2].clamp_min(1e-6)
    u = points_cam[..., 0] / z * k[..., 0, 0] + k[..., 0, 2]
    v = points_cam[..., 1] / z * k[..., 1, 1] + k[..., 1, 2]
    return torch.stack([u, v], dim=-1)


def target_projected_centers_norm(
    target: Mapping[str, torch.Tensor],
    camera_intrinsics: torch.Tensor,
    image_size: torch.Tensor | Sequence[float],
    indices: torch.Tensor | None = None,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    center_cam = target.get("center_cam")
    if center_cam is None:
        center_cam = target.get("gt_center_cam")
    if center_cam is None:
        raise KeyError("target is missing center_cam needed for projected 3D center")

    center_cam = center_cam.to(device=device, dtype=dtype)
    if indices is not None:
        center_cam = center_cam.index_select(
            0,
            indices.to(device=device, dtype=torch.long),
        )
    center_px = project_3d_points(
        center_cam,
        camera_intrinsics.to(device=device, dtype=dtype),
    )
    scale = torch.as_tensor(image_size, device=device, dtype=dtype).clamp_min(1.0)
    return center_px / scale


def unproject_2d_points(
    points_2d: torch.Tensor,
    depth: torch.Tensor,
    camera_intrinsics: torch.Tensor,
) -> torch.Tensor:
    k = _broadcast_camera(camera_intrinsics, points_2d)
    z = depth.squeeze(-1)
    x = (points_2d[..., 0] - k[..., 0, 2]) / k[..., 0, 0].clamp_min(1e-6) * z
    y = (points_2d[..., 1] - k[..., 1, 2]) / k[..., 1, 1].clamp_min(1e-6) * z
    return torch.stack([x, y, z], dim=-1)


def denormalize_reference_points(
    reference_points: torch.Tensor,
    image_size: torch.Tensor | Sequence[Sequence[float]] | Sequence[float],
) -> torch.Tensor:
    _validate_point_references(reference_points, name="reference_points")
    size = torch.as_tensor(
        image_size,
        device=reference_points.device,
        dtype=reference_points.dtype,
    )
    if size.ndim > 1 and size.shape[0] == 1:
        size = size.squeeze(0)
    if size.ndim == 0 or size.shape[-1] != 2:
        raise ValueError(f"image_size must end with 2 values, got {tuple(size.shape)}")
    scale = torch.stack((size[..., 0], size[..., 1]), dim=-1)
    while scale.ndim < reference_points.ndim:
        scale = scale.unsqueeze(-2)
    return reference_points.clamp(0.0, 1.0) * scale.clamp_min(1.0)


def encode_center_offset_asinh(
    delta_norm: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    return torch.asinh(delta_norm / max(float(scale), 1e-6))


def decode_center_offset_asinh(
    encoded_delta: torch.Tensor,
    *,
    scale: float,
    clamp: float,
) -> torch.Tensor:
    return torch.sinh(encoded_delta.clamp(-float(clamp), float(clamp))) * float(scale)


def normalize_delta_scale(
    image_size: torch.Tensor | Sequence[Sequence[float]] | Sequence[float],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    size = torch.as_tensor(image_size, device=device, dtype=dtype)
    if size.ndim > 1 and size.shape[0] == 1:
        size = size.squeeze(0)
    if size.ndim == 0 or size.shape[-1] != 2:
        raise ValueError(f"image_size must end with 2 values, got {tuple(size.shape)}")
    while size.ndim < 2:
        size = size.unsqueeze(0)
    return size.clamp_min(1.0)


def _select_target_rows(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    return tensor.index_select(0, indices.to(device=tensor.device, dtype=torch.long))


def _validate_point_references(reference_points: torch.Tensor, *, name: str) -> None:
    if reference_points.ndim < 1 or int(reference_points.shape[-1]) != 2:
        raise ValueError(
            f"{name} must use current 2D point references ending in 2 values, "
            f"got {tuple(reference_points.shape)}"
        )


def _broadcast_camera(camera_intrinsics: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    k = camera_intrinsics.to(device=ref.device, dtype=ref.dtype)
    if k.ndim == 2:
        k = k.view(1, 3, 3)
    while k.ndim < ref.ndim + 1:
        k = k.unsqueeze(-3)
    return k


def normalize_sincos_01(rot_01: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Project encoded Euler sine/cosine pairs onto their unit circles.

    Values are encoded in ``[0, 1]`` as ``[sin r, cos r, sin p, cos p,
    sin y, cos y]``.  A near-zero pair has undefined angle and deterministically
    falls back to zero angle, i.e. ``[sin, cos] = [0, 1]``.
    """

    if rot_01.shape[-1] != 6:
        raise ValueError(f"rotation_sincos must end with 6 values, got {tuple(rot_01.shape)}")
    if float(eps) <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")

    # Inference commonly runs in bf16/fp16.  Keep the exported rotation in
    # fp32 so unit-norm projection and the derived SO(3) matrix are accurate.
    work = rot_01.float() if rot_01.dtype in (torch.float16, torch.bfloat16) else rot_01
    pairs = (work * 2.0 - 1.0).reshape(*work.shape[:-1], 3, 2)
    norms = torch.linalg.vector_norm(pairs, dim=-1, keepdim=True)
    degenerate = norms <= float(eps)
    unit_pairs = pairs / torch.where(degenerate, torch.ones_like(norms), norms)
    fallback = torch.zeros_like(unit_pairs)
    fallback[..., 1] = 1.0
    unit_pairs = torch.where(degenerate, fallback, unit_pairs)
    return ((unit_pairs.reshape(*work.shape[:-1], 6) + 1.0) * 0.5).clamp(0.0, 1.0)


def sincos_01_to_rotation_matrix(rot_01: torch.Tensor) -> torch.Tensor:
    # Normalise defensively for callers other than Box3DCoder.decode.
    rot = normalize_sincos_01(rot_01) * 2.0 - 1.0
    sr, cr, sp, cp, sy, cy = rot.unbind(-1)
    zeros = torch.zeros_like(sr)
    ones = torch.ones_like(sr)

    rx = torch.stack(
        [ones, zeros, zeros, zeros, cr, -sr, zeros, sr, cr],
        dim=-1,
    ).reshape(*sr.shape, 3, 3)
    ry = torch.stack(
        [cp, zeros, sp, zeros, ones, zeros, -sp, zeros, cp],
        dim=-1,
    ).reshape(*sr.shape, 3, 3)
    rz = torch.stack(
        [cy, -sy, zeros, sy, cy, zeros, zeros, zeros, ones],
        dim=-1,
    ).reshape(*sr.shape, 3, 3)
    return rz @ ry @ rx


def rotation_matrix_to_6d(matrix: torch.Tensor) -> torch.Tensor:
    """Return the first two rows of an SO(3) matrix as a flat 6D code."""

    if matrix.ndim < 2 or tuple(matrix.shape[-2:]) != (3, 3):
        raise ValueError(
            "rotation matrix must end with [3,3], got "
            f"{tuple(matrix.shape)}"
        )
    return matrix[..., :2, :].clone().reshape(*matrix.shape[:-2], 6)


def rotation_6d_to_matrix(rotation_6d: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Project a continuous 6D code to SO(3) with robust Gram--Schmidt."""

    if rotation_6d.ndim < 1 or int(rotation_6d.shape[-1]) != 6:
        raise ValueError(
            "rotation_6d must end with 6 values, got "
            f"{tuple(rotation_6d.shape)}"
        )
    if float(eps) <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    work = (
        rotation_6d.float()
        if rotation_6d.dtype in (torch.float16, torch.bfloat16)
        else rotation_6d
    )
    first, second = work[..., :3], work[..., 3:6]
    first_norm = torch.linalg.vector_norm(first, dim=-1, keepdim=True)
    first_fallback = torch.zeros_like(first)
    first_fallback[..., 0] = 1.0
    first_unit = torch.where(
        first_norm > float(eps),
        first / first_norm.clamp_min(float(eps)),
        first_fallback,
    )

    second_orthogonal = second - (
        first_unit * second
    ).sum(dim=-1, keepdim=True) * first_unit
    second_norm = torch.linalg.vector_norm(
        second_orthogonal, dim=-1, keepdim=True
    )
    # If both predicted vectors are parallel, choose the coordinate axis least
    # aligned with the first vector and orthogonalize it.  This keeps inference
    # finite even for a corrupt checkpoint while the identity initialization
    # keeps ordinary training on the differentiable branch above.
    basis_index = first_unit.abs().argmin(dim=-1)
    basis = torch.nn.functional.one_hot(basis_index, num_classes=3).to(
        device=work.device,
        dtype=work.dtype,
    )
    fallback_orthogonal = basis - (
        first_unit * basis
    ).sum(dim=-1, keepdim=True) * first_unit
    fallback_orthogonal = torch.nn.functional.normalize(
        fallback_orthogonal,
        dim=-1,
        eps=float(eps),
    )
    second_unit = torch.where(
        second_norm > float(eps),
        second_orthogonal / second_norm.clamp_min(float(eps)),
        fallback_orthogonal,
    )
    third_unit = torch.cross(first_unit, second_unit, dim=-1)
    return torch.stack((first_unit, second_unit, third_unit), dim=-2)


def rotation_matrix_to_sincos_01(matrix: torch.Tensor) -> torch.Tensor:
    """Convert an SO(3) matrix to the evaluator's ZYX sine/cosine schema."""

    if matrix.ndim < 2 or tuple(matrix.shape[-2:]) != (3, 3):
        raise ValueError(
            "rotation matrix must end with [3,3], got "
            f"{tuple(matrix.shape)}"
        )
    work = matrix.float() if matrix.dtype in (torch.float16, torch.bfloat16) else matrix
    horizontal = torch.sqrt(
        work[..., 0, 0].square() + work[..., 1, 0].square()
    )
    pitch = torch.atan2(-work[..., 2, 0], horizontal)
    regular = horizontal > 1e-6
    roll = torch.where(
        regular,
        torch.atan2(work[..., 2, 1], work[..., 2, 2]),
        torch.zeros_like(horizontal),
    )
    yaw = torch.where(
        regular,
        torch.atan2(work[..., 1, 0], work[..., 0, 0]),
        torch.atan2(-work[..., 0, 1], work[..., 1, 1]),
    )
    encoded = torch.stack(
        (
            roll.sin(),
            roll.cos(),
            pitch.sin(),
            pitch.cos(),
            yaw.sin(),
            yaw.cos(),
        ),
        dim=-1,
    )
    return ((encoded + 1.0) * 0.5).clamp(0.0, 1.0)
