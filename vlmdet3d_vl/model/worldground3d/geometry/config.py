from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Tuple


@dataclass
class WorldGround3DGeometryConfig:
    num_detection_queries: int = 600
    use_query_denoising: bool = True
    dn_groups: int = 30
    dn_max_queries: int = 600
    dn_negative_ratio: float = 1.0
    dn_box_noise_scale: float = 1.0
    dn_negative_box_noise_scale: float = 1.0
    lambda_denoising: float = 1.0
    detection_point_num_frequencies: int = 8

    ignore_box_iou_threshold: float = 0.5
    center_offset_asinh_scale: float = 0.25
    center_offset_asinh_clamp: float = 6.0
    depth_scale: float = 2.0
    virtual_focal: float = 900.0
    dim_scale: float = 2.0
    rotation_representation: str = "rotation_6d"
    score_cost: float = 5.0
    bbox_cost: float = 5.0
    giou_cost: float = 2.0
    center3d_cost: float = 2.0
    lambda_targetness: float = 5.0
    lambda_2d_l1: float = 5.0
    lambda_2d_giou: float = 2.0
    lambda_delta_2d: float = 10.0
    lambda_depth3d: float = 1.0
    lambda_dim3d: float = 1.0
    lambda_rot3d: float = 1.0
    truncated_regression_loss_weight: float = 0.25
    truncated_center_outside_margin: float = 0.0
    aux_detection_loss_weight: float = 1.0

    init_std: float = 0.02
    detection_head_init_std: float = 0.001
    targetness_prior_prob: float = 0.01
    init_depth: float = 10.0
    init_dims: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0

    def __post_init__(self) -> None:
        self.rotation_representation = str(self.rotation_representation).strip()
        if self.rotation_representation != "rotation_6d":
            raise ValueError(
                "rotation_representation must be 'rotation_6d'"
            )
        for name in (
            "num_detection_queries",
            "dn_groups",
            "dn_max_queries",
            "detection_point_num_frequencies",
        ):
            value = int(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
            setattr(self, name, value)
        if self.num_detection_queries <= 0:
            raise ValueError("num_detection_queries must be positive")

        for name in (
            "dn_negative_ratio",
            "dn_box_noise_scale",
            "dn_negative_box_noise_scale",
            "lambda_denoising",
            "bbox_cost",
            "giou_cost",
            "center3d_cost",
            "lambda_targetness",
            "lambda_2d_l1",
            "lambda_2d_giou",
            "lambda_delta_2d",
            "lambda_depth3d",
            "lambda_dim3d",
            "lambda_rot3d",
            "aux_detection_loss_weight",
            "truncated_regression_loss_weight",
            "truncated_center_outside_margin",
        ):
            if float(getattr(self, name)) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.truncated_regression_loss_weight > 1.0:
            raise ValueError("truncated_regression_loss_weight must be in [0,1]")
        if not 0.0 <= self.ignore_box_iou_threshold <= 1.0:
            raise ValueError("ignore_box_iou_threshold must be in [0,1]")
        if min(
            self.center_offset_asinh_scale,
            self.center_offset_asinh_clamp,
            self.depth_scale,
            self.virtual_focal,
            self.dim_scale,
            self.score_cost,
        ) <= 0.0:
            raise ValueError("box coder scales, virtual_focal, and score_cost must be positive")
        self.init_dims = tuple(float(value) for value in self.init_dims)
        if len(self.init_dims) != 3 or any(value <= 0.0 for value in self.init_dims):
            raise ValueError("init_dims must contain three positive values")
        if not 0.0 < self.targetness_prior_prob < 1.0:
            raise ValueError("targetness_prior_prob must be in (0,1)")
        if not 0.0 <= self.focal_alpha <= 1.0 or self.focal_gamma < 0.0:
            raise ValueError("invalid focal-loss parameters")

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any] | None
    ) -> "WorldGround3DGeometryConfig":
        if data is None:
            return cls()
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unsupported WorldGround3D geometry fields: {sorted(unknown)}")
        return cls(**dict(data))

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["init_dims"] = list(self.init_dims)
        return result
