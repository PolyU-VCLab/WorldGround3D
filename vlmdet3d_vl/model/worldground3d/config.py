# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping, Sequence


QWEN35_MODEL_PRESETS: dict[str, str] = {
    "2b": "Qwen/Qwen3.5-2B",
    "default": "Qwen/Qwen3.5-2B",
    "primary": "Qwen/Qwen3.5-2B",
}

QWEN35_MODEL_REVISIONS: dict[str, str] = {
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}


def build_target_layer_ids(
    num_target_layers: int,
    num_bridge_layers: int,
) -> tuple[int, ...]:
    """Select post-layer features using a uniform layer spacing rule.

    Layers are sampled uniformly from ``start=1`` through
    ``end=num_target_layers-3`` and applies Python's :func:`round` before
    converting each value to an integer.  Layer ids are zero based and refer to
    the output of the selected decoder layer (not the embedding output).
    """

    num_target_layers = int(num_target_layers)
    num_bridge_layers = int(num_bridge_layers)
    if num_target_layers <= 0:
        raise ValueError(
            f"num_target_layers must be positive, got {num_target_layers}"
        )
    if num_bridge_layers <= 0:
        raise ValueError(
            f"num_bridge_layers must be positive, got {num_bridge_layers}"
        )
    start = 1
    end = num_target_layers - 3
    if end < start:
        raise ValueError(
            "Layer selection requires num_target_layers >= 4, got "
            f"{num_target_layers}"
        )
    num_eligible_layers = end - start + 1
    if num_bridge_layers > num_eligible_layers:
        raise ValueError(
            "cannot select distinct teacher layers: "
            f"requested={num_bridge_layers}, available={num_eligible_layers}, "
            f"num_target_layers={num_target_layers}, eligible_ids={start}..{end}"
        )
    if num_bridge_layers == 1:
        return (int(round((start + end) / 2.0)),)

    span = end - start
    selected = tuple(
        int(round(start + (layer_idx * span) / (num_bridge_layers - 1)))
        for layer_idx in range(num_bridge_layers)
    )
    if len(set(selected)) != len(selected):
        raise RuntimeError(
            "Layer selection produced duplicate teacher layers: "
            f"{selected}"
        )
    return selected


@dataclass(frozen=True)
class FrozenBackboneSpec:
    """Shape contract resolved from an official Qwen3.5 HF config."""

    model_type: str
    vocab_size: int
    text_width: int
    text_layers: int
    layer_types: tuple[str, ...]
    text_heads: int
    text_kv_heads: int
    head_dim: int
    vision_width: int
    vision_depth: int
    vision_output_width: int
    vision_heads: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    image_token_id: int
    video_token_id: int | None

    @classmethod
    def from_hf_config(cls, config: Any) -> "FrozenBackboneSpec":
        text_config = _first_config(
            config,
            "text_config",
            "llm_config",
            "language_config",
        )
        vision_config = _first_config(config, "vision_config", "visual_config")
        if text_config is None:
            raise ValueError("Qwen3.5 config is missing text_config")
        if vision_config is None:
            raise ValueError("Qwen3.5 config is missing vision_config")

        model_type = str(_required(config, "model_type"))
        if model_type not in {"qwen3_5", "qwen3.5"}:
            raise ValueError(
                "FrozenQwen35Adapter requires model_type='qwen3_5', got "
                f"{model_type!r}"
            )

        text_width = _positive_int(text_config, "hidden_size", "n_embd")
        text_layers = _positive_int(
            text_config,
            "num_hidden_layers",
            "num_layers",
            "n_layer",
        )
        text_heads = _positive_int(
            text_config,
            "num_attention_heads",
            "n_head",
        )
        text_kv_heads = _optional_positive_int(
            text_config,
            "num_key_value_heads",
            default=text_heads,
        )
        head_dim = _optional_positive_int(
            text_config,
            "head_dim",
            default=text_width // text_heads,
        )
        raw_layer_types = _get(text_config, "layer_types")
        if raw_layer_types is None:
            layer_types = tuple("unknown" for _ in range(text_layers))
        elif isinstance(raw_layer_types, str) or not isinstance(
            raw_layer_types, Sequence
        ):
            raise ValueError("Qwen3.5 text_config.layer_types must be a sequence")
        else:
            layer_types = tuple(str(value) for value in raw_layer_types)
            if len(layer_types) != text_layers:
                raise ValueError(
                    "Qwen3.5 layer_types length does not match num_hidden_layers: "
                    f"{len(layer_types)} vs {text_layers}"
                )

        return cls(
            model_type=model_type,
            vocab_size=_positive_int(text_config, "vocab_size"),
            text_width=text_width,
            text_layers=text_layers,
            layer_types=layer_types,
            text_heads=text_heads,
            text_kv_heads=text_kv_heads,
            head_dim=head_dim,
            vision_width=_positive_int(vision_config, "hidden_size", "embed_dim"),
            vision_depth=_positive_int(
                vision_config,
                "depth",
                "num_hidden_layers",
                "num_layers",
            ),
            vision_output_width=_optional_positive_int(
                vision_config,
                "out_hidden_size",
                "output_hidden_size",
                default=text_width,
            ),
            vision_heads=_positive_int(
                vision_config,
                "num_heads",
                "num_attention_heads",
            ),
            patch_size=_positive_int(vision_config, "patch_size"),
            temporal_patch_size=_positive_int(
                vision_config,
                "temporal_patch_size",
            ),
            spatial_merge_size=_positive_int(
                vision_config,
                "spatial_merge_size",
            ),
            image_token_id=_nonnegative_int(config, "image_token_id"),
            video_token_id=_optional_nonnegative_int(config, "video_token_id"),
        )

    @classmethod
    def from_config(cls, config: Any) -> "FrozenBackboneSpec":
        """Compatibility spelling for callers that already hold an HF config."""

        return cls.from_hf_config(config)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["layer_types"] = list(self.layer_types)
        return data


@dataclass
class WorldGround3DConfig:
    """Qwen3.5 multi-layer concat plus virtual-depth direct DETR config."""

    virtual_focal: float = 900.0

    # Qwen source and trainability.
    qwen_model_id: str = "Qwen/Qwen3.5-2B"
    qwen_revision: str | None = None
    qwen_trust_remote_code: bool = False
    qwen_trainable: bool = False
    qwen_gradient_checkpointing: bool = False
    qwen_online_packing: bool = False
    qwen_use_liger_kernel: bool = False
    qwen_lora_rank: int = 0
    qwen_lora_alpha: float = 32.0
    qwen_lora_dropout: float = 0.05

    # Offline RGB-D Surface16 auxiliary supervision: virtual_xyz offset decoded
    # to metric XYZ with GT camera intrinsics for Smooth L1 loss.
    use_query_surface_xyz: bool = True
    query_surface_xyz_weight: float = 0.2
    query_surface_xyz_beta_m: float = 0.1
    query_surface_xyz_recipe_sha256: str = ""

    # Multi-layer fusion and direct DETR decoder.
    bridge_width: int = 1024
    bridge_layers: int = 6
    bridge_heads: int = 16
    bridge_intermediate_width: int = 4096
    bridge_dropout: float = 0.1
    attention_backend: str = "sdpa"
    decoder_self_attention_fp32: bool = False
    decoder_self_attention_backend: str = "sdpa"
    decoder_cross_attention_backend: str = "sdpa"
    num_teacher_layers: int | None = 5
    teacher_layer_ids: tuple[int, ...] | None = None
    use_activation_checkpointing: bool = False

    # Geometry uses calibration for decoding; supervise the camera head with raw K.
    predict_camera_intrinsics: bool = True
    intrinsics_head_hidden_dim: int = 256
    intrinsic_focal_scale: float = 0.7
    lambda_camera_intrinsics: float = 1.0

    # Fixed learned DETR matching queries and Grounding-DINO-style denoising.
    num_detection_queries: int = 600
    detection_point_num_frequencies: int = 8
    use_query_denoising: bool = True
    dn_groups: int = 5
    dn_max_queries: int = 600
    dn_negative_ratio: float = 1.0
    dn_box_noise_scale: float = 1.0
    dn_negative_box_noise_scale: float = 1.0
    lambda_denoising: float = 1.0

    # Geometry matching and losses.
    ignore_box_iou_threshold: float = 0.5
    center_offset_asinh_scale: float = 0.25
    center_offset_asinh_clamp: float = 6.0
    depth_scale: float = 2.0
    dim_scale: float = 2.0
    rotation_representation: str = "rotation_6d"
    score_cost: float = 2.0
    bbox_cost: float = 5.0
    giou_cost: float = 2.0
    center3d_cost: float = 2.0
    lambda_targetness: float = 2.0
    lambda_2d_l1: float = 5.0
    lambda_2d_giou: float = 2.0
    lambda_delta_2d: float = 10.0
    lambda_depth3d: float = 1.0
    lambda_dim3d: float = 1.0
    lambda_rot3d: float = 1.0
    aux_detection_loss_weight: float = 1.0
    focal_alpha: float = 0.5
    focal_gamma: float = 2.0
    init_depth: float = 10.0
    init_dims: tuple[float, float, float] = (1.0, 1.0, 1.0)

    # Class-agnostic foreground classification and inference.
    targetness_prior_prob: float = 0.01
    inference_topk: int = 100

    def __post_init__(self) -> None:
        self.virtual_focal = float(self.virtual_focal)
        if not math.isfinite(self.virtual_focal) or self.virtual_focal <= 0.0:
            raise ValueError("virtual_focal must be finite and positive")
        if not isinstance(self.use_query_surface_xyz, bool):
            raise ValueError("use_query_surface_xyz must be boolean")
        for name in ("query_surface_xyz_weight", "query_surface_xyz_beta_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
            setattr(self, name, value)
        if self.qwen_revision is None:
            self.qwen_revision = QWEN35_MODEL_REVISIONS.get(self.qwen_model_id)
        for name in (
            "qwen_model_id",
            "attention_backend",
            "decoder_self_attention_backend",
            "decoder_cross_attention_backend",
        ):
            value = str(getattr(self, name)).strip()
            if not value:
                raise ValueError(f"WorldGround3DConfig.{name} must be non-empty")
            setattr(self, name, value)
        for name in (
            "qwen_trainable",
            "qwen_gradient_checkpointing",
            "qwen_online_packing",
            "qwen_use_liger_kernel",
            "use_activation_checkpointing",
            "decoder_self_attention_fp32",
            "predict_camera_intrinsics",
        ):
            setattr(self, name, bool(getattr(self, name)))
        if self.qwen_gradient_checkpointing and not self.qwen_trainable:
            raise ValueError("Qwen gradient checkpointing requires qwen_trainable=True")
        self.qwen_lora_rank = int(self.qwen_lora_rank)
        self.qwen_lora_alpha = float(self.qwen_lora_alpha)
        self.qwen_lora_dropout = float(self.qwen_lora_dropout)
        if self.qwen_lora_rank < 0:
            raise ValueError("qwen_lora_rank must be non-negative")
        if self.qwen_lora_rank and not self.qwen_trainable:
            raise ValueError("Qwen LoRA requires qwen_trainable=True")
        if self.qwen_lora_rank and self.qwen_lora_alpha <= 0.0:
            raise ValueError("qwen_lora_alpha must be > 0 when LoRA is enabled")
        if not 0.0 <= self.qwen_lora_dropout < 1.0:
            raise ValueError("qwen_lora_dropout must be in [0, 1)")
        for name in (
            "bridge_width",
            "bridge_layers",
            "bridge_heads",
            "bridge_intermediate_width",
            "num_detection_queries",
            "detection_point_num_frequencies",
            "inference_topk",
            "intrinsics_head_hidden_dim",
        ):
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"WorldGround3DConfig.{name} must be positive")
            setattr(self, name, value)
        if self.num_teacher_layers is not None:
            self.num_teacher_layers = int(self.num_teacher_layers)
            if self.num_teacher_layers <= 0:
                raise ValueError("num_teacher_layers must be positive when provided")
        self.rotation_representation = str(self.rotation_representation).strip()
        if self.rotation_representation != "rotation_6d":
            raise ValueError(
                "WorldGround3DConfig.rotation_representation must be 'rotation_6d'"
            )
        if self.bridge_width % self.bridge_heads != 0:
            raise ValueError("bridge_width must be divisible by bridge_heads")
        if self.bridge_intermediate_width < self.bridge_width:
            raise ValueError(
                "bridge_intermediate_width must be greater than or equal to bridge_width"
            )
        self.dn_groups = int(self.dn_groups)
        self.dn_max_queries = int(self.dn_max_queries)
        if self.dn_groups < 0 or self.dn_max_queries < 0:
            raise ValueError("dn_groups and dn_max_queries must be non-negative")
        if self.use_query_denoising and self.dn_groups <= 0:
            raise ValueError("query denoising requires dn_groups >= 1")
        if self.attention_backend != "sdpa":
            raise ValueError(
                "WorldGround3DConfig.attention_backend currently supports only 'sdpa'"
            )
        if self.decoder_self_attention_backend not in {
            "sdpa",
            "sdpa_math",
            "sdpa_efficient",
        }:
            raise ValueError(
                "WorldGround3DConfig.decoder_self_attention_backend must be "
                "'sdpa', 'sdpa_math', or 'sdpa_efficient'"
            )
        if self.decoder_cross_attention_backend not in {
            "sdpa",
            "sdpa_math",
            "sdpa_efficient",
            "flash_attn_varlen",
        }:
            raise ValueError(
                "WorldGround3DConfig.decoder_cross_attention_backend must be "
                "'sdpa', 'sdpa_math', 'sdpa_efficient', or 'flash_attn_varlen'"
            )

        for name in (
            "center_offset_asinh_scale",
            "center_offset_asinh_clamp",
            "depth_scale",
            "dim_scale",
            "intrinsic_focal_scale",
        ):
            value = float(getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"WorldGround3DConfig.{name} must be > 0")
            setattr(self, name, value)
        self.bridge_dropout = float(self.bridge_dropout)
        if not 0.0 <= self.bridge_dropout < 1.0:
            raise ValueError("bridge_dropout must be in [0, 1)")

        for name in (
            "dn_negative_ratio",
            "dn_box_noise_scale",
            "dn_negative_box_noise_scale",
            "lambda_denoising",
            "score_cost",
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
            "lambda_camera_intrinsics",
        ):
            value = float(getattr(self, name))
            if value < 0.0:
                raise ValueError(f"WorldGround3DConfig.{name} must be >= 0")
            setattr(self, name, value)
        if not 0.0 <= float(self.ignore_box_iou_threshold) <= 1.0:
            raise ValueError("ignore_box_iou_threshold must be in [0, 1]")
        if not 0.0 <= float(self.focal_alpha) <= 1.0:
            raise ValueError("focal_alpha must be in [0, 1]")
        if float(self.focal_gamma) < 0.0:
            raise ValueError("focal_gamma must be >= 0")
        self.targetness_prior_prob = float(self.targetness_prior_prob)
        if not 0.0 < self.targetness_prior_prob < 1.0:
            raise ValueError("targetness_prior_prob must be in (0, 1)")
        self.init_dims = tuple(float(value) for value in self.init_dims)
        if len(self.init_dims) != 3 or any(value <= 0.0 for value in self.init_dims):
            raise ValueError("init_dims must contain three positive values")
        if self.teacher_layer_ids is not None:
            self.teacher_layer_ids = tuple(int(value) for value in self.teacher_layer_ids)
            if not self.teacher_layer_ids:
                raise ValueError("teacher_layer_ids must be non-empty when provided")
            if any(value < 0 for value in self.teacher_layer_ids):
                raise ValueError("teacher_layer_ids must be non-negative")
            if len(set(self.teacher_layer_ids)) != len(self.teacher_layer_ids):
                raise ValueError(
                    "teacher_layer_ids must contain distinct layer ids, got "
                    f"{self.teacher_layer_ids}"
                )

    @classmethod
    def from_preset(
        cls,
        size: str = "2b",
        **overrides: Any,
    ) -> "WorldGround3DConfig":
        key = str(size).strip().lower().replace("qwen3.5-", "")
        try:
            model_id = QWEN35_MODEL_PRESETS[key]
        except KeyError as error:
            choices = ", ".join(sorted(QWEN35_MODEL_PRESETS))
            raise ValueError(f"unknown Qwen3.5 preset {size!r}; choices: {choices}") from error
        overrides = dict(overrides)
        overrides.setdefault("qwen_model_id", model_id)
        return cls.from_dict(overrides)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "WorldGround3DConfig":
        if data is None:
            return cls()
        values = dict(data)
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unsupported WorldGround3D config fields: {unknown}")
        return cls(**values)

    def resolve_teacher_layer_ids(
        self,
        backbone: FrozenBackboneSpec | int,
    ) -> tuple[int, ...]:
        num_layers = (
            int(backbone.text_layers)
            if isinstance(backbone, FrozenBackboneSpec)
            else int(backbone)
        )
        if self.teacher_layer_ids is None:
            selected_count = self.num_teacher_layers or self.bridge_layers
            return build_target_layer_ids(num_layers, selected_count)
        invalid = [value for value in self.teacher_layer_ids if value >= num_layers]
        if invalid:
            raise ValueError(
                "teacher_layer_ids are outside the Qwen text stack: "
                f"invalid={invalid}, num_layers={num_layers}"
            )
        return self.teacher_layer_ids

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.teacher_layer_ids is not None:
            data["teacher_layer_ids"] = list(self.teacher_layer_ids)
        data["init_dims"] = list(self.init_dims)
        return data


def _get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _first_config(config: Any, *keys: str) -> Any:
    for key in keys:
        value = _get(config, key)
        if value is not None:
            return value
    return None


def _required(config: Any, *keys: str) -> Any:
    for key in keys:
        value = _get(config, key)
        if value is not None:
            return value
    raise ValueError(f"Qwen3.5 config is missing required field {keys[0]!r}")


def _positive_int(config: Any, *keys: str) -> int:
    value = int(_required(config, *keys))
    if value <= 0:
        raise ValueError(f"Qwen3.5 config field {keys[0]!r} must be positive")
    return value


def _nonnegative_int(config: Any, *keys: str) -> int:
    value = int(_required(config, *keys))
    if value < 0:
        raise ValueError(f"Qwen3.5 config field {keys[0]!r} must be non-negative")
    return value


def _optional_positive_int(
    config: Any,
    *keys: str,
    default: int,
) -> int:
    for key in keys:
        value = _get(config, key)
        if value is not None:
            value = int(value)
            if value <= 0:
                raise ValueError(f"Qwen3.5 config field {key!r} must be positive")
            return value
    return int(default)


def _optional_nonnegative_int(config: Any, *keys: str) -> int | None:
    for key in keys:
        value = _get(config, key)
        if value is not None:
            value = int(value)
            if value < 0:
                raise ValueError(
                    f"Qwen3.5 config field {key!r} must be non-negative"
                )
            return value
    return None


__all__ = [
    "FrozenBackboneSpec",
    "QWEN35_MODEL_PRESETS",
    "QWEN35_MODEL_REVISIONS",
    "WorldGround3DConfig",
    "build_target_layer_ids",
]
