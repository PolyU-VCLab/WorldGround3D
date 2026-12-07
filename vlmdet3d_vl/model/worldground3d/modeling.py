# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Qwen3.5 multi-layer single-memory direct DETR for 3D detection."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .geometry import WorldGround3DGeometryConfig
from .geometry.box_coder import Box3DCoder
from .geometry.losses import WorldGround3DGeometryLoss
from .config import WorldGround3DConfig
from .direct_detector import (
    WorldGround3DDetector,
    Direct3DDetectionHead,
    DirectDetectorOutput,
)
from .detr_queries import DETRQueryBatch, DETRQueryBuilder
from .matching import WorldGround3DDETRCriterion
from .query_surface_xyz import QuerySurfaceXYZ
from .qwen_adapter import FrozenQwen35Adapter, FrozenQwen35Output
from .sidecar import (
    CURRENT_SIDECAR_FORMAT,
    SIDECAR_CONFIG_NAME,
    bundle_qwen_backbone,
    load_worldground3d_sidecar,
    save_worldground3d_sidecar,
)


class WorldGround3DForTraining(nn.Module):
    """Train Qwen hidden-state concat fusion plus a single-memory DETR."""

    def __init__(
        self,
        qwen: FrozenQwen35Adapter,
        worldground3d_config: WorldGround3DConfig | Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(qwen, FrozenQwen35Adapter):
            raise TypeError("qwen must be FrozenQwen35Adapter")
        self.worldground3d_config = (
            worldground3d_config
            if isinstance(worldground3d_config, WorldGround3DConfig)
            else WorldGround3DConfig.from_dict(worldground3d_config)
        )
        self.config = self.worldground3d_config
        self.qwen = qwen

        expected_layer_ids = self.worldground3d_config.resolve_teacher_layer_ids(
            self.qwen.spec
        )
        if tuple(self.qwen.layer_ids) != tuple(expected_layer_ids):
            raise ValueError(
                "Qwen adapter layer IDs do not match the WorldGround3D config: "
                f"adapter={tuple(self.qwen.layer_ids)}, expected={expected_layer_ids}"
            )
        cfg = self.worldground3d_config
        self.bridge = WorldGround3DDetector(
            text_width=self.qwen.spec.text_width,
            selected_layer_ids=self.qwen.layer_ids,
            width=cfg.bridge_width,
            num_layers=cfg.bridge_layers,
            num_heads=cfg.bridge_heads,
            intermediate_width=cfg.bridge_intermediate_width,
            dropout=cfg.bridge_dropout,
            use_activation_checkpointing=cfg.use_activation_checkpointing,
            self_attention_backend=cfg.decoder_self_attention_backend,
            self_attention_fp32=cfg.decoder_self_attention_fp32,
            cross_attention_backend=cfg.decoder_cross_attention_backend,
        )
        self.detection_head = Direct3DDetectionHead(
            cfg.bridge_width,
            init_depth=cfg.init_depth,
            init_dims=cfg.init_dims,
            depth_scale=cfg.depth_scale,
            dim_scale=cfg.dim_scale,
            targetness_prior_prob=cfg.targetness_prior_prob,
        )
        geometry_config = _geometry_loss_config(cfg)
        self.box_coder = Box3DCoder(geometry_config)
        self.detr_query_builder = DETRQueryBuilder(
            cfg.bridge_width,
            cfg.num_detection_queries,
            self.box_coder,
            detection_point_num_frequencies=cfg.detection_point_num_frequencies,
            use_query_denoising=cfg.use_query_denoising,
            dn_groups=cfg.dn_groups,
            dn_max_queries=cfg.dn_max_queries,
            dn_negative_ratio=cfg.dn_negative_ratio,
            dn_box_noise_scale=cfg.dn_box_noise_scale,
            dn_negative_box_noise_scale=cfg.dn_negative_box_noise_scale,
        )
        geometry_loss = WorldGround3DGeometryLoss(geometry_config, self.box_coder)
        self.detr_criterion = WorldGround3DDETRCriterion.from_config(cfg, geometry_loss)
        self.camera_intrinsics_head = nn.Sequential(
            nn.LayerNorm(self.qwen.spec.text_width),
            nn.Linear(self.qwen.spec.text_width, cfg.intrinsics_head_hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.intrinsics_head_hidden_dim, 4),
        )
        nn.init.zeros_(self.camera_intrinsics_head[-1].weight)
        nn.init.zeros_(self.camera_intrinsics_head[-1].bias)
        with torch.random.fork_rng(devices=[]):
            self.query_surface_xyz = (
                QuerySurfaceXYZ(cfg.bridge_width, beta=cfg.query_surface_xyz_beta_m)
                if cfg.use_query_surface_xyz
                else None
            )
        self._configure_backbone_trainability()

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | None = None,
        *,
        worldground3d_config: WorldGround3DConfig | Mapping[str, Any] | None = None,
        sidecar_path: str | Path | None = None,
        torch_dtype: torch.dtype | str | None = torch.bfloat16,
        device: torch.device | str | None = None,
        qwen_kwargs: Mapping[str, Any] | None = None,
    ) -> "WorldGround3DForTraining":
        """Load Qwen, construct direct DETR, then restore an optional sidecar."""

        saved_config = None
        if sidecar_path is not None:
            config_path = Path(sidecar_path) / SIDECAR_CONFIG_NAME
            saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        if worldground3d_config is None:
            worldground3d_config = saved_config
        cfg = WorldGround3DConfig.from_dict(
            worldground3d_config.to_dict()
            if isinstance(worldground3d_config, WorldGround3DConfig)
            else worldground3d_config
        )
        if saved_config and saved_config.get("qwen_model_id") == "./backbone":
            # The sidecar and its bundled backbone are a single checkpoint.
            cfg.qwen_model_id = "./backbone"
        elif model_name_or_path is not None:
            cfg.qwen_model_id = str(model_name_or_path)

        resolved_qwen_kwargs = dict(qwen_kwargs or {})
        if resolved_qwen_kwargs.get("device_map") is not None:
            raise ValueError(
                "qwen_kwargs['device_map'] is unsupported: selected hidden states, "
                "and WorldGround3D must share one device; use the explicit device "
                "argument or let the training runtime move the model"
            )
        qwen_source = cfg.qwen_model_id
        if sidecar_path is not None and qwen_source.startswith(("./", "../")):
            # Relative backbone ids are stored relative to the sidecar directory,
            # not to the caller's working directory.
            bundled = (Path(sidecar_path) / qwen_source).resolve()
            if not bundled.is_dir():
                raise FileNotFoundError(f"Missing bundled Qwen backbone: {bundled}")
            qwen_source = str(bundled)
        qwen = FrozenQwen35Adapter.from_pretrained(
            qwen_source,
            worldground3d_config=cfg,
            torch_dtype=torch_dtype,
            trainable=cfg.qwen_trainable,
            gradient_checkpointing=cfg.qwen_gradient_checkpointing,
            **resolved_qwen_kwargs,
        )
        # The manifest records the portable id, not this machine's absolute path.
        qwen.model_id = cfg.qwen_model_id
        if device is not None:
            # The CLI moves the processor batch to this same device.
            qwen.to(device=torch.device(device))
        qwen_parameter = next(qwen.parameters(), None)
        qwen_floating_parameter = next(
            (
                parameter
                for parameter in qwen.parameters()
                if torch.is_floating_point(parameter)
            ),
            None,
        )
        teacher_device = (
            torch.device(device)
            if device is not None
            else (qwen_parameter.device if qwen_parameter is not None else torch.device("cpu"))
        )
        # Transformers accepts string dtypes (notably ``"auto"``).  The loaded
        # Qwen parameters are the source of truth for detector precision.
        teacher_dtype = (
            qwen_floating_parameter.dtype
            if qwen_floating_parameter is not None
            else (torch_dtype if isinstance(torch_dtype, torch.dtype) else None)
        )
        model = cls(qwen, cfg)
        trainable_dtype = (
            teacher_dtype if teacher_dtype is not None else torch.float32
        )
        model._move_trainable_modules(device=teacher_device, dtype=trainable_dtype)
        if sidecar_path is not None:
            model.load_sidecar(sidecar_path)
        return model

    def train(self, mode: bool = True) -> "WorldGround3DForTraining":
        super().train(mode)
        self.qwen.train(mode if self.worldground3d_config.qwen_trainable else False)
        return self

    def _configure_backbone_trainability(self) -> None:
        cfg = self.worldground3d_config
        if bool(getattr(self.qwen, "trainable", False)) != cfg.qwen_trainable:
            raise ValueError("Qwen adapter trainability disagrees with model config")
        self.qwen.train(self.training if cfg.qwen_trainable else False)

    def _move_trainable_modules(
        self,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        for module in (
            self.detr_query_builder,
            self.bridge,
            self.detection_head,
            self.camera_intrinsics_head,
            self.query_surface_xyz,
        ):
            if module is None:
                continue
            module.to(device=device, dtype=dtype)

    def manifest(self) -> dict[str, Any]:
        cfg = self.worldground3d_config
        architecture = {
            "name": "direct_detr",
            "hidden_size": int(self.worldground3d_config.bridge_width),
            "decoder_layers": int(self.worldground3d_config.bridge_layers),
            "decoder_heads": int(self.worldground3d_config.bridge_heads),
            "object_queries": "fixed-learned-point-queries",
            "memory": "qwen-selected-hidden-states-concat-linear-rmsnorm",
            "classification": "binary-foreground-focal",
            "rotation": self.worldground3d_config.rotation_representation,
            "query_denoising": bool(self.worldground3d_config.use_query_denoising),
            "camera_intrinsics": "worldground3d-input-k-mask-with-raw-k-loss",
            "camera_encoding": "none",
            "depth": dict(
                parameterization="log_virtual_z",
                focal="sqrt_fx_fy_after_augmentation",
                reference_focal=cfg.virtual_focal,
                training_decode="gt_k",
                missing_k_inference_decode="predicted_k",
            ),
            "cross_attention_position": "vision-only-normalized-2d-sincos-key",
        }
        if cfg.use_query_surface_xyz:
            architecture["query_surface_xyz"] = dict(
                points=16,
                strata=[4, 4],
                coordinate_system="opencv_camera",
                space="virtual_xyz",
                units="scaled_camera_coordinates",
                target="gt_surface_xyz_times_gt_focal_scale",
                prediction="scaled_predicted_center_plus_direct_virtual_offset",
                scale="virtual_focal/sqrt(fx*fy)_augmented_gt_k",
                loss_space="metric",
                loss="smooth_l1_mean_xyz_after_gt_k_metric_decode",
                query_width=cfg.bridge_width,
                hidden_width=cfg.bridge_width,
                point_weights="unit",
                inputs=["object_query", "normalized_pixel_xy"],
                ray_width=32,
                center_intrinsics="gt",
                offset_loss=False,
                center_detached=False,
                offset_checkpoint_semantics="virtual_xyz_not_metric",
                direct_dimensions_rotation_coupling=False,
                beta_m=cfg.query_surface_xyz_beta_m,
                weight=cfg.query_surface_xyz_weight,
                warmup_steps=0,
                recipe_sha256=cfg.query_surface_xyz_recipe_sha256,
                inference_enabled=False,
            )
        return {
            "format": CURRENT_SIDECAR_FORMAT,
            "architecture": architecture,
            "qwen": {
                "model_id": self.qwen.model_id or self.worldground3d_config.qwen_model_id,
                "revision": self.qwen.revision,
                "spec": self.qwen.spec.to_dict(),
                "selected_layer_ids": list(self.qwen.layer_ids),
                "trainable": bool(self.worldground3d_config.qwen_trainable),
                "lora": {
                    "rank": int(self.worldground3d_config.qwen_lora_rank),
                    "alpha": float(self.worldground3d_config.qwen_lora_alpha),
                    "dropout": float(self.worldground3d_config.qwen_lora_dropout),
                    "target": "all-linear",
                },
            },
        }

    def state_dict(
        self,
        destination: dict[str, torch.Tensor] | None = None,
        prefix: str = "",
        keep_vars: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Expose only restorable trainable state to distributed checkpoints.

        Frozen backbone tensors are immutable external dependencies named in
        :meth:`manifest`; serializing them in every training checkpoint would
        turn a sidecar into a multi-billion-parameter duplicate.
        Prefix-aware filtering keeps this safe when a DDP-style parent asks the
        child to append into a shared destination mapping.
        """

        created_destination = destination is None
        if destination is None:
            destination = OrderedDict()
        state = super().state_dict(
            destination=destination,
            prefix=prefix,
            keep_vars=keep_vars,
        )
        allowed = {
            f"{prefix}{name}"
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        for name in tuple(state):
            if name.startswith(prefix) and name not in allowed:
                del state[name]
        # Match nn.Module.state_dict's OrderedDict metadata behavior when this
        # method created the destination itself.
        if created_destination and not hasattr(state, "_metadata"):
            state._metadata = OrderedDict()  # type: ignore[attr-defined]
        return state

    def save_pretrained(
        self,
        save_directory: str | Path,
        *,
        safe_serialization: bool = True,
        **_: Any,
    ) -> Path:
        """Export a relocatable v1 sidecar with the frozen Qwen backbone."""
        config = self.worldground3d_config.to_dict()
        manifest = self.manifest()
        bundle_qwen_backbone(
            self.qwen.backbone_source or config["qwen_model_id"],
            self.qwen.revision,
            Path(save_directory),
        )
        config["qwen_model_id"] = "./backbone"
        manifest["qwen"]["model_id"] = "./backbone"
        return save_worldground3d_sidecar(
            self,
            save_directory,
            config=config,
            manifest=manifest,
            safe_serialization=safe_serialization,
        )

    def load_sidecar(self, directory: str | Path) -> dict[str, Any]:
        return load_worldground3d_sidecar(
            self,
            directory,
            expected_manifest=self.manifest(),
            expected_config=self.worldground3d_config.to_dict(),
        )

    def forward(
        self,
        batch: Any | None = None,
        *,
        qwen_inputs: Mapping[str, Any] | None = None,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        category_text: str | Sequence[str] | None = None,
        K: torch.Tensor | None = None,
        camera_intrinsics: torch.Tensor | None = None,
        image_size: torch.Tensor | None = None,
        targets: Sequence[Mapping[str, torch.Tensor]] | None = None,
        geometry_loss_valid_mask: torch.Tensor | None = None,
        geometry_loss_mask: torch.Tensor | None = None,
        input_camera_intrinsics_mask: torch.Tensor | None = None,
        return_worldground3d_outputs: bool = False,
        **qwen_model_inputs: Any,
    ) -> tuple[Any, ...]:
        """Run Qwen once, then decode its fused hidden-state memory."""

        values = {
            "qwen_inputs": qwen_inputs,
            "category_text": category_text,
            "K": K if K is not None else camera_intrinsics,
            "image_size": image_size,
            "targets": targets,
            "geometry_loss_valid_mask": (
                geometry_loss_valid_mask
                if geometry_loss_valid_mask is not None
                else geometry_loss_mask
            ),
            "input_camera_intrinsics_mask": input_camera_intrinsics_mask,
        }
        if batch is not None:
            payload = batch.to_dict() if hasattr(batch, "to_dict") else dict(batch)
            for name in tuple(values):
                if values[name] is None and name in payload:
                    values[name] = payload.pop(name)
            batch_qwen = payload.pop("qwen_inputs", None)
            if values["qwen_inputs"] is None:
                values["qwen_inputs"] = batch_qwen
            if payload:
                unknown = ", ".join(sorted(payload))
                raise TypeError(f"unsupported WorldGround3D batch fields: {unknown}")

        unsupported_depth = sorted(
            name
            for name in qwen_model_inputs
            if name == "depth" or name.startswith("depth_")
        )
        if unsupported_depth:
            raise TypeError(
                "RGB-only WorldGround3D does not accept depth inputs: "
                f"{unsupported_depth}"
            )
        removed_text_fields = sorted(
            name
            for name in (
                "category_token_ids",
                "category_token_mask",
                "none_token_ids",
            )
            if name in qwen_model_inputs
        )
        if removed_text_fields:
            raise TypeError(
                "WorldGround3D category conditioning comes from the Qwen prompt; "
                f"removed token-label fields are unsupported: {removed_text_fields}"
            )
        qwen_call = dict(values["qwen_inputs"] or {})
        if input_ids is not None:
            qwen_call["input_ids"] = input_ids
        if attention_mask is not None:
            qwen_call["attention_mask"] = attention_mask
        qwen_call.update(qwen_model_inputs)
        result = self.forward_components(
            qwen_inputs=qwen_call,
            category_text=values["category_text"],
            camera_intrinsics=values["K"],
            image_size=values["image_size"],
            targets=values["targets"],
            geometry_loss_valid_mask=values["geometry_loss_valid_mask"],
            input_camera_intrinsics_mask=values["input_camera_intrinsics_mask"],
        )
        model_output = result["pred_target_logits"][..., :1]
        if return_worldground3d_outputs or not self.training:
            return model_output, None, result
        total = result.get("loss")
        if total is None:
            return model_output, None
        log_o2m_losses = self.detr_criterion.num_groups > 1
        logs = {
            # The generic trainer scales every log value by the number of
            # accumulation microbatches and reduces it across data ranks.
            # Expose a uniform floating-point logging contract so true division
            # and ReduceOp.AVG are both valid.
            f"worldground3d/{name}": value.detach().float()
            for name, value in result["losses"].items()
            if torch.is_tensor(value)
            and (log_o2m_losses or not _is_o2m_loss_name(name))
        }
        logs["loss/total"] = total.detach().float()
        return model_output, None, total, logs

    def forward_components(
        self,
        *,
        qwen_inputs: Mapping[str, Any],
        category_text: str | Sequence[str] | None,
        camera_intrinsics: torch.Tensor | None,
        image_size: torch.Tensor | None,
        targets: Sequence[Mapping[str, torch.Tensor]] | None,
        geometry_loss_valid_mask: torch.Tensor | None,
        input_camera_intrinsics_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if "input_ids" not in qwen_inputs:
            raise ValueError("Qwen3.5 WorldGround3D requires qwen_inputs['input_ids']")
        if image_size is None:
            raise ValueError("WorldGround3D requires image_size")
        if camera_intrinsics is None:
            if self.training:
                raise ValueError("Training requires target camera intrinsics K")
            camera_intrinsics = torch.eye(3).expand(len(qwen_inputs["input_ids"]), 3, 3).clone()
            input_camera_intrinsics_mask = torch.zeros(len(qwen_inputs["input_ids"]), dtype=torch.bool)
        qwen_call = dict(qwen_inputs)
        qwen_call.pop("image_counts", None)
        qwen_call.pop("visual_prompt_points", None)
        qwen_call.pop("visual_prompt_mask", None)
        qwen_call.pop("image_valid_bounds", None)
        qwen_call["return_last_hidden_state"] = False
        qwen_output = self.qwen(**qwen_call)
        return self.forward_from_qwen_output(
            qwen_output,
            qwen_inputs=qwen_inputs,
            category_text=category_text,
            camera_intrinsics=camera_intrinsics,
            image_size=image_size,
            targets=targets,
            geometry_loss_valid_mask=geometry_loss_valid_mask,
            input_camera_intrinsics_mask=input_camera_intrinsics_mask,
        )

    def forward_from_qwen_output(
        self,
        qwen_output: FrozenQwen35Output,
        *,
        qwen_inputs: Mapping[str, Any],
        category_text: str | Sequence[str] | None,
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
        targets: Sequence[Mapping[str, torch.Tensor]] | None = None,
        geometry_loss_valid_mask: torch.Tensor | None = None,
        input_camera_intrinsics_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Decode 3D boxes from already computed Qwen selected hidden states.

        ``qwen_output`` rows must align with ``qwen_inputs['input_ids']``. This
        lets callers reuse one image-prefix cache across many prompts.
        """

        input_ids = qwen_inputs["input_ids"]
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
            raise ValueError("qwen input_ids must be a [B,L] tensor")
        batch_size = int(input_ids.shape[0])
        image_size = torch.as_tensor(image_size)
        camera_intrinsics = torch.as_tensor(camera_intrinsics)
        if tuple(image_size.shape) != (batch_size, 2):
            raise ValueError("image_size must be [B,2] in [width,height] order")
        if tuple(camera_intrinsics.shape) != (batch_size, 3, 3):
            raise ValueError("camera intrinsics must be [B,3,3]")

        bridge_dtype = self.bridge.context_fusion.projection.weight.dtype
        bridge_device = qwen_output.selected_hidden_states[0].device
        memory_position_encoding = _build_qwen_vision_memory_position_encoding(
            input_ids=qwen_inputs["input_ids"],
            attention_mask=qwen_output.attention_mask,
            image_grid_thw=qwen_inputs.get("image_grid_thw"),
            image_counts=qwen_inputs.get("image_counts"),
            image_token_id=self.qwen.spec.image_token_id,
            spatial_merge_size=self.qwen.spec.spatial_merge_size,
            width=self.worldground3d_config.bridge_width,
            device=bridge_device,
            dtype=bridge_dtype,
        )
        target_camera_intrinsics = camera_intrinsics.to(
            device=bridge_device, dtype=torch.float32
        )
        image_size_device = image_size.to(device=bridge_device, dtype=torch.float32)
        camera_context = self._prepare_camera_context(
            qwen_output,
            qwen_inputs=qwen_inputs,
            target_camera_intrinsics=target_camera_intrinsics,
            image_size=image_size_device,
            input_mask=input_camera_intrinsics_mask,
        )
        detr_queries = self.detr_query_builder(
            batch_size,
            targets=targets,
            # Calibration dropout affects conditioning only. DN targets always
            # use the annotated K, exactly like matching and geometry losses.
            camera_intrinsics=target_camera_intrinsics,
            image_size=image_size_device,
            sample_valid_mask=geometry_loss_valid_mask,
            device=bridge_device,
            dtype=bridge_dtype,
            visual_prompt_points=qwen_inputs.get('visual_prompt_points'),
            visual_prompt_mask=qwen_inputs.get('visual_prompt_mask'),
        )
        bridge_output = self.bridge(
            detr_queries.queries,
            detr_queries.padding_mask,
            object_self_attention_mask=detr_queries.self_attention_mask,
            selected_qwen_hidden_states=qwen_output.selected_hidden_states,
            qwen_context_padding_mask=~qwen_output.attention_mask.bool(),
            memory_position_encoding=memory_position_encoding,
        )
        predictions = self._predict_geometry(bridge_output, detr_queries)
        result: dict[str, Any] = {
            **predictions,
            "qwen_output": qwen_output,
            "detr_queries": detr_queries,
            "bridge_output": bridge_output,
            "object_query_padding_mask": predictions[
                "object_query_padding_mask"
            ],
            "selected_layer_ids": tuple(qwen_output.layer_ids),
            "visual_prompt_mask": qwen_inputs.get('visual_prompt_mask'),
            **camera_context,
        }

        if self.training and targets is not None:
            geometry_losses, match_bundle = self.detr_criterion(
                predictions,
                targets,
                target_camera_intrinsics.to(device=predictions["pred_box2d"].device),
                image_size_device.to(device=predictions["pred_box2d"].device),
                object_query_padding_mask=predictions[
                    "object_query_padding_mask"
                ],
                sample_valid_mask=geometry_loss_valid_mask,
            )
            losses = dict(geometry_losses)
            if any('task' in target for target in targets):
                category_rows = [target for target in targets if target.get('task') == 'category']
                visual_rows = [target for target in targets if target.get('task') == 'visual_prompt']
                stats = {
                    'metric_category_negative_fraction': sum(bool(t.get('is_negative')) for t in category_rows) / max(1, len(category_rows)),
                    'metric_category_empty_negative_pool_fraction': sum(bool(t.get('negative_pool_empty')) for t in category_rows) / max(1, len(category_rows)),
                    'metric_visual_prompts_per_image': sum(len(t['gt_boxes2d_xyxy']) for t in visual_rows) / max(1, len(visual_rows)),
                    'metric_ldcm_available_fraction': sum(bool(t.get('ldcm_available')) for t in targets) / len(targets),
                    'metric_nonpositive_center_depth_count': sum(t.get('nonpositive_center_depth_count', 0) for t in targets),
                }
                losses.update({key: target_camera_intrinsics.new_tensor(value) for key, value in stats.items()})
            camera_valid = torch.tensor(
                [bool(target.get('camera_intrinsics_valid', True)) for target in targets],
                device=bridge_device, dtype=torch.bool,
            )
            if geometry_loss_valid_mask is not None:
                camera_valid &= torch.as_tensor(geometry_loss_valid_mask, device=bridge_device, dtype=torch.bool)
            camera_loss = _camera_intrinsics_loss(
                camera_context["predicted_camera_intrinsics"],
                target_camera_intrinsics,
                image_size_device,
                camera_valid,
            )
            losses["loss_camera_intrinsics"] = camera_loss
            losses["metric_camera_input_fraction"] = camera_context[
                "input_camera_intrinsics_valid"
            ].float().mean()
            total = (
                geometry_losses["loss_geometry"]
                + float(self.worldground3d_config.lambda_camera_intrinsics) * camera_loss
            )
            if self.query_surface_xyz is not None:
                with torch.autocast(
                    device_type=predictions["pred_reg3d"].device.type, enabled=False
                ):
                    surface_centers = self.box_coder.decode(
                        predictions["pred_box2d"][:, 0].float(),
                        predictions["pred_reg3d"][:, 0].float(),
                        target_camera_intrinsics.float(),
                        image_size_device.float(),
                        predictions["pred_reference_points"][:, 0].float(),
                    )["center_cam"]
                surface_scale = (
                    self.box_coder.metric_depth_factor(
                        target_camera_intrinsics.float(), surface_centers[:, 0, 2]
                    )
                    .reciprocal()
                    .detach()
                )
                xyz, diagnostics = self.query_surface_xyz(
                    bridge_output.object_states,
                    match_bundle,
                    targets,
                    num_denoising_queries=int(detr_queries.num_denoising_queries),
                    predicted_centers=surface_centers,
                    virtual_scale=surface_scale,
                )
                weighted = xyz * self.worldground3d_config.query_surface_xyz_weight
                losses.update(diagnostics)
                losses.update(
                    loss_query_surface_xyz=xyz,
                    loss_query_surface_xyz_weighted=weighted,
                )
                total = total + weighted
            losses["loss_total"] = total
            result.update(loss=total, losses=losses, match_bundle=match_bundle)
        elif not self.training:
            self._add_inference_outputs(
                result,
                category_text=category_text,
                camera_intrinsics=camera_context["effective_camera_intrinsics"],
                image_size=image_size_device,
            )
        return result


    def _prepare_camera_context(
        self,
        qwen_output: FrozenQwen35Output,
        *,
        qwen_inputs: Mapping[str, Any],
        target_camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
        input_mask: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        hidden = qwen_output.selected_hidden_states[-1]
        token_mask = torch.as_tensor(
            qwen_inputs.get("mm_token_type_ids", qwen_output.attention_mask),
            device=hidden.device,
            dtype=torch.bool,
        )
        token_mask &= qwen_output.attention_mask.to(device=hidden.device).bool()
        missing_image_tokens = ~token_mask.any(dim=1)
        if bool(missing_image_tokens.any().item()):
            token_mask[missing_image_tokens] = qwen_output.attention_mask[
                missing_image_tokens
            ].to(device=hidden.device).bool()
        pooled = (
            hidden * token_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        ).sum(dim=1) / token_mask.sum(dim=1).clamp_min(1).unsqueeze(-1)
        raw_parameters = self.camera_intrinsics_head(pooled)
        predicted = _decode_camera_intrinsics(
            raw_parameters.float(),
            image_size,
            focal_scale=self.worldground3d_config.intrinsic_focal_scale,
        )
        batch_size = int(hidden.shape[0])
        if input_mask is None:
            input_valid = torch.ones(
                batch_size, device=hidden.device, dtype=torch.bool
            )
        else:
            input_valid = torch.as_tensor(
                input_mask, device=hidden.device, dtype=torch.bool
            ).flatten()
            if int(input_valid.numel()) != batch_size:
                raise ValueError("input_camera_intrinsics_mask batch mismatch")
        effective = (
            target_camera_intrinsics
            if self.training
            else torch.where(
                input_valid[:, None, None],
                target_camera_intrinsics,
                predicted,
            )
        )
        return {
            "predicted_camera_intrinsics": predicted,
            "effective_camera_intrinsics": effective,
            "target_camera_intrinsics": target_camera_intrinsics,
            "input_camera_intrinsics_valid": input_valid,
        }

    def _predict_geometry(
        self,
        bridge_output: DirectDetectorOutput,
        detr_queries: DETRQueryBatch,
    ) -> dict[str, Any]:
        batch_size, num_groups, num_queries, width = map(
            int, bridge_output.object_states.shape
        )
        expected_queries = (
            int(detr_queries.num_denoising_queries)
            + int(detr_queries.num_matching_queries)
        )
        if num_queries != expected_queries:
            raise ValueError(
                "bridge/query-builder object counts disagree: "
                f"bridge={num_queries}, builder={expected_queries}"
            )
        references = detr_queries.reference_points[:, None].expand(
            -1, num_groups, -1, -1
        )
        flat_states = bridge_output.object_states.reshape(
            batch_size * num_groups, num_queries, width
        )
        flat_references = references.reshape(
            batch_size * num_groups, num_queries, 2
        )
        flat = self.detection_head(flat_states, flat_references)
        raw_output = {
            name: value.reshape(batch_size, num_groups, *value.shape[1:])
            for name, value in flat.items()
        }
        output = _split_denoising_predictions(raw_output, detr_queries)
        aux_outputs = []
        for states in bridge_output.auxiliary_object_states:
            aux_flat = self.detection_head(
                states.reshape(batch_size * num_groups, num_queries, width),
                flat_references,
            )
            raw_aux_output = {
                name: value.reshape(batch_size, num_groups, *value.shape[1:])
                for name, value in aux_flat.items()
            }
            aux_outputs.append(
                _split_denoising_predictions(raw_aux_output, detr_queries)
            )
        output["aux_outputs"] = tuple(aux_outputs)
        dn_size = int(detr_queries.num_denoising_queries)
        output["object_query_padding_mask"] = detr_queries.padding_mask[:, dn_size:]
        return output

    @torch.no_grad()
    def _add_inference_outputs(
        self,
        result: dict[str, Any],
        *,
        category_text: str | Sequence[str] | None,
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
    ) -> None:
        if category_text is None:
            raise ValueError("inference requires category_text for raw decisions")
        target_logits = result["pred_target_logits"][:, 0]
        valid_queries = ~result["object_query_padding_mask"].bool()
        scores2d = target_logits.float().sigmoid().masked_fill(
            ~valid_queries,
            float("nan"),
        )
        decoded = self.box_coder.decode(
            result["pred_box2d"][:, 0].float(),
            result["pred_reg3d"][:, 0].float(),
            camera_intrinsics.to(device=target_logits.device, dtype=torch.float32),
            image_size.to(device=target_logits.device, dtype=torch.float32),
            result["pred_reference_points"][:, 0].float(),
        )
        result.update(
            pred_scores2d=scores2d,
            pred_boxes3d=decoded,
            decode_intrinsics=camera_intrinsics,
            decode_intrinsics_source=tuple('input' if valid else 'predicted' for valid in
                result['input_camera_intrinsics_valid'].detach().cpu().tolist()),
            inference_topk=int(self.worldground3d_config.inference_topk),
        )


def _build_qwen_vision_memory_position_encoding(
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    image_grid_thw: Any,
    image_token_id: int,
    spatial_merge_size: int,
    width: int,
    device: torch.device | str,
    dtype: torch.dtype,
    temperature: float = 10_000.0,
    image_counts: Any = None,
) -> torch.Tensor:
    """Build standard DETR sine/cosine 2D PE for Qwen vision tokens only."""

    input_ids = torch.as_tensor(input_ids, device=device)
    attention_mask = torch.as_tensor(
        attention_mask, device=device, dtype=torch.bool
    )
    if input_ids.ndim != 2 or tuple(attention_mask.shape) != tuple(input_ids.shape):
        raise ValueError("input_ids and attention_mask must align as [B,S]")
    if image_grid_thw is None:
        raise ValueError("vision memory position encoding requires image_grid_thw")
    grid = torch.as_tensor(image_grid_thw, device=device, dtype=torch.long)
    if grid.ndim == 1:
        grid = grid.unsqueeze(0)
    batch_size, sequence_length = map(int, input_ids.shape)
    counts = torch.as_tensor(image_counts if image_counts is not None else [1] * batch_size, dtype=torch.long).reshape(-1).tolist()
    if len(counts) != batch_size or any(count not in (1, 2) for count in counts):
        raise ValueError("image_counts must contain one or two images per sample")
    if tuple(grid.shape) != (sum(counts), 3):
        raise ValueError(
            "one image_grid_thw row is required per detector sample: "
            f"got {tuple(grid.shape)}, expected {(batch_size, 3)}"
        )
    merge = int(spatial_merge_size)
    width = int(width)
    if merge <= 0:
        raise ValueError("spatial_merge_size must be positive")
    if width <= 0 or width % 4:
        raise ValueError("DETR 2D sine/cosine width must be positive and divisible by 4")
    if not torch.empty((), dtype=dtype).is_floating_point():
        raise TypeError("memory position encoding dtype must be floating point")

    output = torch.zeros(
        batch_size,
        sequence_length,
        width,
        device=device,
        dtype=dtype,
    )
    num_pos_feats = width // 2
    dim_t = torch.arange(num_pos_feats, device=device, dtype=torch.float32)
    dim_t = float(temperature) ** (
        2 * torch.div(dim_t, 2, rounding_mode="floor") / num_pos_feats
    )
    vision_mask = (input_ids == int(image_token_id)) & attention_mask
    scale = 2.0 * math.pi
    grid_index = 0
    for batch_index in range(batch_size):
        row_token_indices = vision_mask[batch_index].nonzero(as_tuple=False).flatten()
        token_offset = 0
        for _ in range(counts[batch_index]):
            temporal, patch_height, patch_width = (
                int(value) for value in grid[grid_index].tolist()
            )
            if temporal != 1:
                raise ValueError("WorldGround3D image memory requires one temporal grid slice")
            if patch_height % merge or patch_width % merge:
                raise ValueError("image grid must be divisible by spatial_merge_size")
            height = patch_height // merge
            width_grid = patch_width // merge
            expected_tokens = height * width_grid
            token_indices = row_token_indices[token_offset:token_offset + expected_tokens]
            if int(token_indices.numel()) != expected_tokens:
                raise ValueError(
                    "Qwen image-token count does not match its merged 2D grid: "
                    f"row={batch_index}, tokens={int(token_indices.numel())}, "
                    f"grid={height}x{width_grid}"
                )
            y, x = torch.meshgrid(
                torch.arange(1, height + 1, device=device, dtype=torch.float32),
                torch.arange(1, width_grid + 1, device=device, dtype=torch.float32),
                indexing="ij",
            )
            y = y.reshape(-1, 1) / float(height) * scale
            x = x.reshape(-1, 1) / float(width_grid) * scale
            pos_y = y / dim_t
            pos_x = x / dim_t
            pos_y = torch.stack(
                (pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=-1
            ).flatten(1)
            pos_x = torch.stack(
                (pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=-1
            ).flatten(1)
            position = torch.cat((pos_y, pos_x), dim=-1).to(dtype=dtype)
            output[batch_index].index_copy_(0, token_indices, position)
            token_offset += expected_tokens
            grid_index += 1
        if token_offset != row_token_indices.numel():
            raise ValueError("image token count differs from image grids")
    return output


def _split_denoising_predictions(
    raw_output: Mapping[str, torch.Tensor],
    queries: DETRQueryBatch,
) -> dict[str, Any]:
    """Keep DN reconstruction outputs separate from Hungarian predictions."""

    dn_size = int(queries.num_denoising_queries)
    total_queries = dn_size + int(queries.num_matching_queries)
    output: dict[str, Any] = {}
    dn_output: dict[str, torch.Tensor] = {}
    batch_size = int(queries.queries.shape[0])
    for name, value in raw_output.items():
        if not torch.is_tensor(value) or value.ndim < 3:
            raise ValueError(f"raw prediction {name} must be a grouped query tensor")
        if int(value.shape[0]) != batch_size or int(value.shape[2]) != total_queries:
            raise ValueError(
                f"raw prediction {name} does not align with [DN|matching] queries: "
                f"got {tuple(value.shape)}, expected batch={batch_size}, "
                f"queries={total_queries}"
            )
        output[name] = value[:, :, dn_size:]
        if dn_size:
            if int(value.shape[1]) != 1:
                raise ValueError(
                    "query denoising requires exactly one DETR group"
                )
            dn_output[name] = value[:, 0, :dn_size]
    if dn_size:
        if queries.dn_meta is None:
            raise ValueError("denoising predictions require DN metadata")
        output["dn_outputs"] = dn_output
        output["dn_meta"] = queries.dn_meta
    return output


def _is_o2m_loss_name(name: str) -> bool:
    """Return whether a scalar belongs to the optional multi-group objective."""

    return (
        name == "loss_o2m"
        or name.startswith("loss_o2m_")
        or name == "loss_aux_o2m"
        or name.startswith("loss_aux_o2m_")
    )


def _decode_camera_intrinsics(
    parameters: torch.Tensor,
    image_size: torch.Tensor,
    *,
    focal_scale: float,
) -> torch.Tensor:
    """Decode ``[log_fx,log_fy,cx_logit,cy_logit]`` to finite pixel K."""

    if parameters.ndim != 2 or int(parameters.shape[-1]) != 4:
        raise ValueError("camera parameters must have shape [B,4]")
    size = image_size.to(device=parameters.device, dtype=parameters.dtype)
    width = size[:, 0].clamp_min(1.0)
    height = size[:, 1].clamp_min(1.0)
    base_focal = float(focal_scale) * torch.sqrt(width.square() + height.square())
    focal = parameters[:, :2].clamp(-10.0, 10.0).exp() * base_focal[:, None]
    principal = parameters[:, 2:].sigmoid() * size
    zero = torch.zeros_like(width)
    one = torch.ones_like(width)
    return torch.stack(
        (
            torch.stack((focal[:, 0], zero, principal[:, 0]), dim=-1),
            torch.stack((zero, focal[:, 1], principal[:, 1]), dim=-1),
            torch.stack((zero, zero, one), dim=-1),
        ),
        dim=-2,
    )


def _camera_intrinsics_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    image_size: torch.Tensor,
    sample_valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Supervise against every valid, canvas-aligned annotated K.

    The input-conditioning mask deliberately does not participate here.
    """

    size = image_size.to(device=predicted.device, dtype=torch.float32)
    target = target.to(device=predicted.device, dtype=torch.float32)
    predicted = predicted.float()
    valid = torch.isfinite(target).flatten(1).all(dim=1)
    valid &= (target[:, 0, 0] > 1e-6) & (target[:, 1, 1] > 1e-6)
    if sample_valid_mask is not None:
        sample_valid = torch.as_tensor(
            sample_valid_mask, device=predicted.device, dtype=torch.bool
        ).flatten()
        if int(sample_valid.numel()) != int(predicted.shape[0]):
            raise ValueError("geometry loss mask batch mismatch for camera loss")
        valid &= sample_valid
    if not bool(valid.any().item()):
        return predicted.sum() * 0.0
    pred = predicted[valid]
    truth = target[valid]
    valid_size = size[valid].clamp_min(1.0)
    focal_loss = (
        pred[:, (0, 1), (0, 1)].clamp_min(1e-6).log()
        - truth[:, (0, 1), (0, 1)].clamp_min(1e-6).log()
    ).abs().sum(dim=-1)
    principal_loss = (
        (pred[:, (0, 1), (2, 2)] - truth[:, (0, 1), (2, 2)]).abs()
        / valid_size
    ).sum(dim=-1)
    return (focal_loss + principal_loss).mean().clamp(max=10.0)


def _geometry_loss_config(cfg: WorldGround3DConfig) -> WorldGround3DGeometryConfig:
    return WorldGround3DGeometryConfig(
        num_detection_queries=cfg.num_detection_queries,
        use_query_denoising=cfg.use_query_denoising,
        dn_groups=max(1, cfg.dn_groups),
        dn_max_queries=cfg.dn_max_queries,
        dn_negative_ratio=cfg.dn_negative_ratio,
        dn_box_noise_scale=cfg.dn_box_noise_scale,
        dn_negative_box_noise_scale=cfg.dn_negative_box_noise_scale,
        lambda_denoising=(
            cfg.lambda_denoising if cfg.use_query_denoising else 0.0
        ),
        detection_point_num_frequencies=cfg.detection_point_num_frequencies,
        ignore_box_iou_threshold=cfg.ignore_box_iou_threshold,
        center_offset_asinh_scale=cfg.center_offset_asinh_scale,
        center_offset_asinh_clamp=cfg.center_offset_asinh_clamp,
        depth_scale=cfg.depth_scale,
        virtual_focal=cfg.virtual_focal,
        dim_scale=cfg.dim_scale,
        rotation_representation=cfg.rotation_representation,
        score_cost=cfg.score_cost,
        bbox_cost=cfg.bbox_cost,
        giou_cost=cfg.giou_cost,
        center3d_cost=cfg.center3d_cost,
        lambda_targetness=cfg.lambda_targetness,
        lambda_2d_l1=cfg.lambda_2d_l1,
        lambda_2d_giou=cfg.lambda_2d_giou,
        lambda_delta_2d=cfg.lambda_delta_2d,
        lambda_depth3d=cfg.lambda_depth3d,
        lambda_dim3d=cfg.lambda_dim3d,
        lambda_rot3d=cfg.lambda_rot3d,
        aux_detection_loss_weight=cfg.aux_detection_loss_weight,
        focal_alpha=cfg.focal_alpha,
        focal_gamma=cfg.focal_gamma,
        init_depth=cfg.init_depth,
        init_dims=cfg.init_dims,
    )


__all__ = ["WorldGround3DForTraining"]
