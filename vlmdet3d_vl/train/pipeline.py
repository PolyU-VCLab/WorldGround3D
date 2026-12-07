# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.


import torch

from vlmdet3d.core.context import global_context as gpc
from vlmdet3d.utils.logger import get_logger
from vlmdet3d_vl.model.worldground3d import (
    WorldGround3DConfig,
    WorldGround3DForTraining,
)
logger = get_logger(__file__)


def get_model(model_args, data_args):  # pylint: disable=unused-argument
    model_type = str(gpc.config.get("model_type", "WORLDGROUND3D"))
    if model_type == "WORLDGROUND3D":
        return _get_worldground3d_model(model_args)
    raise ValueError("model_type must be 'WORLDGROUND3D'")


def _get_worldground3d_model(model_args):
    overrides = dict(model_args.get("worldground3d_config", {}))
    qwen_model_id = model_args.get(
        "qwen_model_id", model_args.get("model_name_or_path", None)
    )
    if qwen_model_id is not None:
        overrides["qwen_model_id"] = str(qwen_model_id)
    for name in ("qwen_revision", "qwen_trust_remote_code"):
        value = model_args.get(name, None)
        if value is not None:
            overrides[name] = value
    cfg = WorldGround3DConfig.from_dict(overrides)
    dtype = _resolve_torch_dtype(model_args.get("dtype", "torch.bfloat16"))
    sidecar_path = model_args.get("sidecar_path", None)
    # GroundVerse constructs and owns the official processor in its dataset.
    # Loading the same processor again inside every training model rank wastes
    # host memory and startup I/O; inference keeps the model-loader default.
    qwen_kwargs = {"load_processor": False}
    attention_backend = model_args.get(
        "attn_implementation", cfg.attention_backend
    )
    if attention_backend and attention_backend != "auto":
        qwen_kwargs["attn_implementation"] = attention_backend
    if gpc.is_rank_for_log():
        logger.info(
            "Building WorldGround3DDetector with Qwen3.5: "
            f"qwen_trainable={cfg.qwen_trainable}; "
            f"qwen_lora_rank={cfg.qwen_lora_rank}"
        )
        logger.info(
            f"Qwen={cfg.qwen_model_id}; "
            f"decoder_width={cfg.bridge_width}; decoder_layers={cfg.bridge_layers}; "
            f"decoder_heads={cfg.bridge_heads}; "
            f"decoder_head_dim={cfg.bridge_width // cfg.bridge_heads}; "
            f"decoder_intermediate_width={cfg.bridge_intermediate_width}; "
            f"decoder_dropout={cfg.bridge_dropout}; "
            f"decoder_self_attention={cfg.decoder_self_attention_backend}; "
            f"decoder_cross_attention={cfg.decoder_cross_attention_backend}; "
            f"teacher_features="
            f"{cfg.num_teacher_layers or cfg.bridge_layers}"
        )
    model = WorldGround3DForTraining.from_pretrained(
        cfg.qwen_model_id,
        worldground3d_config=cfg,
        sidecar_path=sidecar_path,
        torch_dtype=dtype,
        qwen_kwargs=qwen_kwargs,
    )
    if gpc.is_rank_for_log():
        logger.info(f"Qwen3.5 WorldGround3D trainable summary: {_parameter_summary(model)}")
        logger.info(f"Selected Qwen teacher layers: {model.qwen.layer_ids}")
    return model


def _resolve_torch_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    name = str(dtype).split(".")[-1]
    if not hasattr(torch, name):
        raise ValueError(f"Unsupported torch dtype: {dtype}")
    resolved = getattr(torch, name)
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"Unsupported torch dtype: {dtype}")
    return resolved


def _parameter_summary(model) -> dict[str, float]:
    def count(module, *, trainable_only: bool = False) -> int:
        if module is None:
            return 0
        return sum(
            p.numel()
            for p in module.parameters()
            if (p.requires_grad or not trainable_only)
        )

    vlm = getattr(model, "qwen", None)
    geometry = getattr(model, "bridge", None)
    total = count(model)
    trainable = count(model, trainable_only=True)
    return {
        "total_b": round(total / 1e9, 4),
        "trainable_b": round(trainable / 1e9, 4),
        "vlm_total_b": round(count(vlm) / 1e9, 4),
        "vlm_trainable_b": round(count(vlm, trainable_only=True) / 1e9, 4),
        "geometry_total_b": round(count(geometry) / 1e9, 4),
        "geometry_trainable_b": round(count(geometry, trainable_only=True) / 1e9, 4),
    }
