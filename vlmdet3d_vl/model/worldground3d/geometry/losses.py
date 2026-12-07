# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .box_coder import (
    Box3DCoder,
    decode_center_offset_asinh,
    rotation_6d_to_matrix,
    target_projected_centers_norm,
)
from .config import WorldGround3DGeometryConfig
from .matcher import HungarianMatcherNoClass, batched_linear_sum_assignment, prepare_reg3d_for_loss
from .utils import box_cxcywh_to_xyxy, generalized_box_iou, normalize_xyxy_boxes


_MAIN_LOSS_KEYS = (
    "loss_targetness",
    "loss_2d_l1",
    "loss_2d_giou",
    "loss_delta_2d",
    "loss_depth3d",
    "loss_dim3d",
    "loss_rot3d",
)


class WorldGround3DGeometryLoss(nn.Module):
    """Single-group Hungarian, auxiliary, and denoising objectives.

    The caller must pass the camera-intrinsics regression matrix aligned to the model's
    resized/cropped/padded image canvas, including input-masked samples, and a
    detached predicted K only for genuinely uncalibrated samples.  A 2D-only target stays in Hungarian
    matching and the 2D losses, while ``gt_3d_valid_mask`` gates every 3D term.
    """

    def __init__(
        self,
        config: WorldGround3DGeometryConfig | Mapping[str, Any] | None = None,
        box_coder: Box3DCoder | None = None,
        matcher: HungarianMatcherNoClass | None = None,
    ) -> None:
        super().__init__()
        self.config = (
            config
            if isinstance(config, WorldGround3DGeometryConfig)
            else WorldGround3DGeometryConfig.from_dict(config)
        )
        self.box_coder = box_coder or Box3DCoder(self.config)
        self.matcher = matcher or HungarianMatcherNoClass(self.config, self.box_coder)

    def forward(
        self,
        outputs: Mapping[str, Any],
        targets: Optional[Sequence[Mapping[str, torch.Tensor]]] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        image_size: Optional[torch.Tensor] = None,
        sample_valid_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        zero = _prediction_zero(outputs)
        if targets is None or camera_intrinsics is None or image_size is None:
            losses = {
                **_zero_detection_losses(zero),
                **_zero_aux_detection_losses(zero),
                **_zero_denoising_losses(zero),
                **_zero_aux_denoising_losses(zero),
            }
        else:
            aux_outputs = outputs.get("aux_outputs")
            main_indices, aux_indices = self._match_layers_batched(
                outputs,
                aux_outputs,
                targets=targets,
                camera_intrinsics=camera_intrinsics,
                image_size=image_size,
                sample_valid_mask=sample_valid_mask,
            )
            losses = self.detection_loss(
                outputs,
                targets=targets,
                camera_intrinsics=camera_intrinsics,
                image_size=image_size,
                sample_valid_mask=sample_valid_mask,
                indices=main_indices,
            )
            losses.update(
                self.aux_detection_loss(
                    aux_outputs,
                    targets=targets,
                    camera_intrinsics=camera_intrinsics,
                    image_size=image_size,
                    sample_valid_mask=sample_valid_mask,
                    zero_like=outputs["pred_target_logits"],
                    indices_per_layer=aux_indices,
                )
            )
            losses.update(
                self.denoising_loss(
                    outputs,
                    sample_valid_mask=sample_valid_mask,
                    zero_like=outputs["pred_target_logits"],
                )
            )
            losses.update(
                self.aux_denoising_loss(
                    aux_outputs,
                    sample_valid_mask=sample_valid_mask,
                    zero_like=outputs["pred_target_logits"],
                )
            )

        losses = _loss_dict_to_fp32(losses)
        main_total = (
            float(self.config.lambda_targetness) * losses["loss_targetness"]
            + float(self.config.lambda_2d_l1) * losses["loss_2d_l1"]
            + float(self.config.lambda_2d_giou) * losses["loss_2d_giou"]
            + float(self.config.lambda_delta_2d) * losses["loss_delta_2d"]
            + float(self.config.lambda_depth3d) * losses["loss_depth3d"]
            + float(self.config.lambda_dim3d) * losses["loss_dim3d"]
            + float(self.config.lambda_rot3d) * losses["loss_rot3d"]
        )
        auxiliary_total = float(self.config.aux_detection_loss_weight) * (
            float(self.config.lambda_targetness) * losses["loss_aux_targetness"]
            + float(self.config.lambda_2d_l1) * losses["loss_aux_2d_l1"]
            + float(self.config.lambda_2d_giou) * losses["loss_aux_2d_giou"]
            + float(self.config.lambda_delta_2d) * losses["loss_aux_delta_2d"]
            + float(self.config.lambda_depth3d) * losses["loss_aux_depth3d"]
            + float(self.config.lambda_dim3d) * losses["loss_aux_dim3d"]
            + float(self.config.lambda_rot3d) * losses["loss_aux_rot3d"]
        )
        denoising_total = float(self.config.lambda_denoising) * (
            float(self.config.lambda_targetness) * losses["loss_dn_targetness"]
            + float(self.config.lambda_2d_l1) * losses["loss_dn_2d_l1"]
            + float(self.config.lambda_2d_giou) * losses["loss_dn_2d_giou"]
            + float(self.config.lambda_delta_2d) * losses["loss_dn_delta_2d"]
            + float(self.config.lambda_depth3d) * losses["loss_dn_depth3d"]
            + float(self.config.lambda_dim3d) * losses["loss_dn_dim3d"]
            + float(self.config.lambda_rot3d) * losses["loss_dn_rot3d"]
        )
        auxiliary_denoising_total = (
            float(self.config.aux_detection_loss_weight)
            * float(self.config.lambda_denoising)
            * (
                float(self.config.lambda_targetness) * losses["loss_aux_dn_targetness"]
                + float(self.config.lambda_2d_l1) * losses["loss_aux_dn_2d_l1"]
                + float(self.config.lambda_2d_giou) * losses["loss_aux_dn_2d_giou"]
                + float(self.config.lambda_delta_2d) * losses["loss_aux_dn_delta_2d"]
                + float(self.config.lambda_depth3d) * losses["loss_aux_dn_depth3d"]
                + float(self.config.lambda_dim3d) * losses["loss_aux_dn_dim3d"]
                + float(self.config.lambda_rot3d) * losses["loss_aux_dn_rot3d"]
            )
        )
        losses["loss_aux_detection"] = auxiliary_total
        losses["loss_denoising"] = denoising_total
        losses["loss_aux_denoising"] = auxiliary_denoising_total
        losses["loss_geometry"] = (
            main_total
            + auxiliary_total
            + denoising_total
            + auxiliary_denoising_total
        )
        losses = _loss_dict_to_fp32(losses)
        _assert_finite_loss_dict(losses)
        return losses

    @torch.no_grad()
    def _match_layers_batched(
        self,
        main_outputs: Mapping[str, torch.Tensor],
        aux_outputs: Any,
        *,
        targets: Sequence[Mapping[str, torch.Tensor]],
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
        sample_valid_mask: Optional[torch.Tensor],
    ) -> tuple[
        Optional[list[tuple[torch.Tensor, torch.Tensor]]],
        list[list[tuple[torch.Tensor, torch.Tensor]]],
    ]:
        """Match all decoder layers with one device-to-host synchronization."""

        device = main_outputs["pred_target_logits"].device
        valid_sample = _sample_valid_mask(
            targets,
            device,
            sample_valid_mask=sample_valid_mask,
        )
        if not torch.any(valid_sample):
            return None, []

        valid_indices = valid_sample.nonzero(as_tuple=False).flatten()
        valid_targets = [targets[int(index)] for index in valid_indices.tolist()]
        valid_camera = camera_intrinsics.index_select(0, valid_indices)
        valid_image_size = image_size.index_select(0, valid_indices)
        target_cache = self.matcher.build_target_cache(
            valid_targets,
            valid_camera,
            valid_image_size,
            device=device,
        )

        layers: list[Mapping[str, torch.Tensor]] = [main_outputs]
        if aux_outputs:
            layers.extend(aux_outputs)
        all_costs: list[Optional[torch.Tensor]] = []
        for layer in layers:
            valid_layer = _select_output_batch(layer, valid_indices)
            all_costs.extend(self.matcher.compute_costs(valid_layer, target_cache))

        solved = batched_linear_sum_assignment(all_costs, device=device)
        samples_per_layer = len(valid_targets)
        matched_layers = [
            solved[offset : offset + samples_per_layer]
            for offset in range(0, len(solved), samples_per_layer)
        ]
        return matched_layers[0], matched_layers[1:]

    def detection_loss(
        self,
        outputs: Mapping[str, torch.Tensor],
        targets: Sequence[Mapping[str, torch.Tensor]],
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
        sample_valid_mask: Optional[torch.Tensor] = None,
        prediction_valid_mask: Optional[torch.Tensor] = None,
        indices: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> dict[str, torch.Tensor]:
        pred_logits = outputs["pred_target_logits"].float()
        pred_boxes = outputs["pred_box2d"].float()
        pred_reg3d = prepare_reg3d_for_loss(outputs["pred_reg3d"].float())
        references = outputs["pred_reference_points"].float()
        _validate_detection_batch_alignment(
            pred_logits=pred_logits,
            pred_boxes=pred_boxes,
            pred_reg3d=pred_reg3d,
            reference_points=references,
            targets=targets,
            camera_intrinsics=camera_intrinsics,
            image_size=image_size,
            sample_valid_mask=sample_valid_mask,
            prediction_valid_mask=prediction_valid_mask,
        )

        # Every head remains in the autograd graph even on a rank containing
        # only 2D-only rows; distributed overlap-sync installs parameter hooks.
        zero = (
            _zero_loss_like(pred_logits)
            + _zero_loss_like(pred_boxes)
            + _zero_loss_like(pred_reg3d)
        )
        valid_sample = _sample_valid_mask(
            targets,
            pred_logits.device,
            sample_valid_mask=sample_valid_mask,
        )
        valid_indices = valid_sample.nonzero(as_tuple=False).flatten()
        valid_targets = [targets[int(index)] for index in valid_indices.tolist()]
        valid_outputs = _select_output_batch(outputs, valid_indices)
        if prediction_valid_mask is None:
            prediction_valid = torch.ones_like(pred_logits, dtype=torch.bool)
        else:
            prediction_valid = torch.as_tensor(
                prediction_valid_mask,
                device=pred_logits.device,
                dtype=torch.bool,
            )
        valid_prediction = prediction_valid.index_select(0, valid_indices)
        # K defines a regression target; it is never optimized through the box
        # objective.  The missing-K predictor has its dedicated camera-intrinsics loss.
        valid_camera = camera_intrinsics.index_select(0, valid_indices).float().detach()
        valid_image_size = image_size.index_select(0, valid_indices).float()

        if indices is None:
            indices = self.matcher(
                valid_outputs,
                valid_targets,
                valid_camera,
                valid_image_size,
            )
        elif len(indices) != len(valid_targets):
            raise ValueError(
                "WorldGround3D geometry matching indices are misaligned: "
                f"indices={len(indices)}, valid_samples={len(valid_targets)}"
            )

        target_labels = torch.zeros_like(valid_outputs["pred_target_logits"])
        classification_valid = torch.ones_like(target_labels, dtype=torch.bool)
        source_boxes: list[torch.Tensor] = []
        target_boxes: list[torch.Tensor] = []
        source_reg3d: list[torch.Tensor] = []
        target_reg3d: list[torch.Tensor] = []
        source_references: list[torch.Tensor] = []
        target_projected_centers: list[torch.Tensor] = []
        regression_weights: list[torch.Tensor] = []
        num_positive = 0

        for batch_idx, (source_idx, target_idx) in enumerate(indices):
            source_idx = source_idx.to(device=pred_logits.device, dtype=torch.long)
            target_idx = target_idx.to(device=pred_logits.device, dtype=torch.long)
            if source_idx.numel() == 0:
                continue
            target_labels[batch_idx, source_idx] = 1.0
            target = valid_targets[batch_idx]
            normalized_boxes = self.box_coder.normalize_target_box2d(
                target,
                valid_image_size[batch_idx],
            ).to(device=pred_boxes.device, dtype=torch.float32)
            class_mask = torch.as_tensor(target.get('gt_classification_valid_mask', torch.ones(len(normalized_boxes))), device=pred_logits.device, dtype=torch.bool).index_select(0, target_idx)
            classification_valid[batch_idx, source_idx] = class_mask
            selected_boxes = normalized_boxes.index_select(0, target_idx)
            box_mask = torch.as_tensor(target.get('gt_2d_valid_mask', torch.ones(len(normalized_boxes))), device=pred_logits.device, dtype=torch.bool).index_select(0, target_idx)
            source_boxes.append(valid_outputs["pred_box2d"][batch_idx].index_select(0, source_idx)[box_mask])
            target_boxes.append(selected_boxes[box_mask])
            num_positive += int(class_mask.sum())

            target_valid_3d = _target_3d_valid_mask(
                target,
                int(normalized_boxes.shape[0]),
                device=pred_logits.device,
            ).index_select(0, target_idx)
            if not torch.any(target_valid_3d):
                continue
            source_idx_3d = source_idx[target_valid_3d]
            target_idx_3d = target_idx[target_valid_3d]
            reference_3d = valid_outputs["pred_reference_points"][batch_idx].index_select(
                0,
                source_idx_3d,
            )
            try:
                encoded_target = self.box_coder.target_reg3d(
                    target,
                    valid_camera[batch_idx],
                    reference_points=reference_3d,
                    image_size=valid_image_size[batch_idx],
                    indices=target_idx_3d,
                )
                projected_target = target_projected_centers_norm(
                    target,
                    valid_camera[batch_idx],
                    valid_image_size[batch_idx],
                    target_idx_3d,
                    device=pred_reg3d.device,
                    dtype=torch.float32,
                )
            except KeyError:
                continue
            source_reg3d.append(
                prepare_reg3d_for_loss(valid_outputs["pred_reg3d"])[batch_idx].index_select(
                    0,
                    source_idx_3d,
                )
            )
            target_reg3d.append(
                encoded_target.to(device=pred_reg3d.device, dtype=torch.float32)
            )
            source_references.append(
                reference_3d.to(device=pred_reg3d.device, dtype=torch.float32)
            )
            target_projected_centers.append(projected_target)
            regression_weights.append(
                _truncated_regression_loss_weights(
                    projected_center_norm=projected_target,
                    config=self.config,
                    dtype=torch.float32,
                )
            )

        if source_boxes:
            source_boxes_tensor = torch.cat(source_boxes, dim=0)
            target_boxes_tensor = torch.cat(target_boxes, dim=0)
            valid_2d = (
                torch.isfinite(source_boxes_tensor).all(dim=-1)
                & torch.isfinite(target_boxes_tensor).all(dim=-1)
            )
        else:
            source_boxes_tensor = pred_boxes.new_empty((0, 4))
            target_boxes_tensor = pred_boxes.new_empty((0, 4))
            valid_2d = torch.zeros(0, device=pred_boxes.device, dtype=torch.bool)

        if source_reg3d:
            source_reg3d_tensor = torch.cat(source_reg3d, dim=0)
            target_reg3d_tensor = torch.cat(target_reg3d, dim=0)
            source_references_tensor = torch.cat(source_references, dim=0)
            target_centers_tensor = torch.cat(target_projected_centers, dim=0)
            regression_weights_tensor = torch.cat(regression_weights, dim=0)
            valid_3d = (
                torch.isfinite(source_reg3d_tensor).all(dim=-1)
                & torch.isfinite(target_reg3d_tensor).all(dim=-1)
                & torch.isfinite(source_references_tensor).all(dim=-1)
                & torch.isfinite(target_centers_tensor).all(dim=-1)
                & torch.isfinite(regression_weights_tensor)
            )
        else:
            source_reg3d_tensor = pred_reg3d.new_empty((0, 12))
            target_reg3d_tensor = pred_reg3d.new_empty((0, 12))
            source_references_tensor = pred_reg3d.new_empty((0, 2))
            target_centers_tensor = pred_reg3d.new_empty((0, 2))
            regression_weights_tensor = pred_reg3d.new_empty((0,))
            valid_3d = torch.zeros(0, device=pred_reg3d.device, dtype=torch.bool)

        normalizer, normalizer_2d, normalizer_3d = _distributed_normalizers(
            (num_positive, valid_2d.sum(), valid_3d.sum()),
            device=pred_logits.device,
            dtype=torch.float32,
        ).unbind()
        targetness_mask = _suppress_ignore_region_negatives(
            pred_boxes=valid_outputs["pred_box2d"],
            target_labels=target_labels,
            targets=valid_targets,
            image_size=valid_image_size,
            base_mask=(
                valid_prediction
                & classification_valid
                & torch.isfinite(valid_outputs["pred_target_logits"])
                & torch.isfinite(target_labels)
            ),
            iou_threshold=float(self.config.ignore_box_iou_threshold),
        )
        if torch.any(targetness_mask):
            loss_targetness = sigmoid_focal_loss(
                valid_outputs["pred_target_logits"][targetness_mask],
                target_labels[targetness_mask],
                alpha=float(self.config.focal_alpha),
                gamma=float(self.config.focal_gamma),
                reduction="sum",
            ) / normalizer
        else:
            loss_targetness = zero

        if torch.any(valid_2d):
            source_2d = source_boxes_tensor[valid_2d]
            target_2d = target_boxes_tensor[valid_2d]
            loss_2d_l1 = F.l1_loss(source_2d, target_2d, reduction="sum") / normalizer_2d
            giou = generalized_box_iou(
                box_cxcywh_to_xyxy(source_2d),
                box_cxcywh_to_xyxy(target_2d),
            )
            loss_2d_giou = (1.0 - torch.diag(giou)).sum() / normalizer_2d
        else:
            loss_2d_l1 = zero
            loss_2d_giou = zero

        if torch.any(valid_3d):
            source_3d = source_reg3d_tensor[valid_3d]
            target_3d = target_reg3d_tensor[valid_3d]
            reference_3d = source_references_tensor[valid_3d]
            projected_center_3d = target_centers_tensor[valid_3d]
            weight_3d = regression_weights_tensor[valid_3d]
            loss_delta_2d = _projected_center_loss(
                source_3d[:, :2],
                projected_center_3d,
                normalizer_3d,
                reference_points=reference_3d,
                center_offset_asinh_scale=float(self.config.center_offset_asinh_scale),
                center_offset_asinh_clamp=float(self.config.center_offset_asinh_clamp),
                weight=weight_3d,
            )
            loss_depth3d = _depth_loss(
                source_3d[:, 2:3],
                target_3d[:, 2:3],
                normalizer_3d,
                depth_scale=float(self.config.depth_scale),
                weight=weight_3d,
            )
            loss_dim3d = _dimension_loss(
                source_3d[:, 3:6],
                target_3d[:, 3:6],
                normalizer_3d,
                dim_scale=float(self.config.dim_scale),
                weight=weight_3d,
            )
            loss_rot3d = _rotation_6d_loss(
                source_3d[:, 6:12],
                target_3d[:, 6:12],
                normalizer_3d,
                weight=weight_3d,
            )
        else:
            loss_delta_2d = zero
            loss_depth3d = zero
            loss_dim3d = zero
            loss_rot3d = zero

        return {
            "loss_targetness": loss_targetness,
            "loss_2d_l1": loss_2d_l1,
            "loss_2d_giou": loss_2d_giou,
            "loss_delta_2d": loss_delta_2d,
            "loss_depth3d": loss_depth3d,
            "loss_dim3d": loss_dim3d,
            "loss_rot3d": loss_rot3d,
        }

    def aux_detection_loss(
        self,
        aux_outputs: Any,
        targets: Sequence[Mapping[str, torch.Tensor]],
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
        sample_valid_mask: Optional[torch.Tensor],
        zero_like: torch.Tensor,
        indices_per_layer: Optional[
            Sequence[list[tuple[torch.Tensor, torch.Tensor]]]
        ] = None,
    ) -> dict[str, torch.Tensor]:
        zero = _zero_loss_like(zero_like)
        if not aux_outputs or float(self.config.aux_detection_loss_weight) == 0.0:
            return _zero_aux_detection_losses(zero)

        totals = _zero_detection_losses(zero)
        count = 0
        for layer_idx, layer in enumerate(aux_outputs):
            layer_indices = (
                indices_per_layer[layer_idx]
                if indices_per_layer is not None and layer_idx < len(indices_per_layer)
                else None
            )
            current = self.detection_loss(
                layer,
                targets=targets,
                camera_intrinsics=camera_intrinsics,
                image_size=image_size,
                sample_valid_mask=sample_valid_mask,
                indices=layer_indices,
            )
            for key in _MAIN_LOSS_KEYS:
                totals[key] = totals[key] + current[key]
            count += 1
        if count == 0:
            return _zero_aux_detection_losses(zero)
        return {
            f"loss_aux_{key.removeprefix('loss_')}": totals[key] / float(count)
            for key in _MAIN_LOSS_KEYS
        }

    def denoising_loss(
        self,
        outputs: Mapping[str, Any],
        sample_valid_mask: Optional[torch.Tensor],
        zero_like: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if (
            float(self.config.lambda_denoising) == 0.0
            or "dn_outputs" not in outputs
            or "dn_meta" not in outputs
        ):
            if float(self.config.lambda_denoising) > 0:
                # Visual-only ranks have no DN queries. They still participate
                # in the same count reduction as category ranks in a mixed job.
                _distributed_normalizers((0, 0, 0), device=zero_like.device, dtype=torch.float32)
            return _zero_denoising_losses(_zero_loss_like(zero_like))

        dn_outputs = outputs["dn_outputs"]
        dn_meta = outputs["dn_meta"]
        pred_logits = dn_outputs["pred_target_logits"].float()
        pred_boxes = dn_outputs["pred_box2d"].float()
        pred_reg3d = prepare_reg3d_for_loss(dn_outputs["pred_reg3d"].float())
        references = dn_outputs.get("pred_reference_points")
        if not torch.is_tensor(references):
            references = dn_meta["reference_points"]
        references = references.to(device=pred_reg3d.device, dtype=torch.float32)
        if references.shape != pred_reg3d.shape[:-1] + (2,):
            raise ValueError(
                "DN point references must have shape [B,Qdn,2], got "
                f"{tuple(references.shape)} for reg3d {tuple(pred_reg3d.shape)}"
            )

        zero = (
            _zero_loss_like(pred_logits)
            + _zero_loss_like(pred_boxes)
            + _zero_loss_like(pred_reg3d)
        )
        valid_mask = dn_meta["valid_mask"].to(
            device=pred_logits.device,
            dtype=torch.bool,
        )
        positive_mask = dn_meta["positive_mask"].to(
            device=pred_logits.device,
            dtype=torch.bool,
        )
        if valid_mask.shape != pred_logits.shape or positive_mask.shape != pred_logits.shape:
            raise ValueError("DN masks must match pred_target_logits")
        if sample_valid_mask is not None:
            sample_valid = sample_valid_mask.to(
                device=pred_logits.device,
                dtype=torch.bool,
            ).flatten()
            if int(sample_valid.numel()) != int(pred_logits.shape[0]):
                raise ValueError("DN sample_valid_mask batch mismatch")
            valid_mask = valid_mask & sample_valid[:, None]
            positive_mask = positive_mask & sample_valid[:, None]
        positive_mask = positive_mask & valid_mask

        target_labels = dn_meta["target_labels"].to(
            device=pred_logits.device,
            dtype=torch.float32,
        )
        target_boxes = dn_meta["target_boxes"].to(
            device=pred_boxes.device,
            dtype=torch.float32,
        )
        target_reg3d = dn_meta["target_reg3d"].to(
            device=pred_reg3d.device,
            dtype=torch.float32,
        )
        projected_centers = dn_meta["target_projected_centers"].to(
            device=pred_reg3d.device,
            dtype=torch.float32,
        )
        target_valid_3d = dn_meta["target_3d_valid_mask"].to(
            device=pred_reg3d.device,
            dtype=torch.bool,
        )
        for name, value, tail in (
            ("target_boxes", target_boxes, 4),
            ("target_reg3d", target_reg3d, 12),
            ("target_projected_centers", projected_centers, 2),
        ):
            if value.shape != pred_logits.shape + (tail,):
                raise ValueError(f"DN {name} shape does not match predictions")
        if target_valid_3d.shape != pred_logits.shape:
            raise ValueError("DN target_3d_valid_mask shape does not match predictions")

        source_boxes = pred_boxes[positive_mask]
        selected_target_boxes = target_boxes[positive_mask]
        source_reg3d = pred_reg3d[positive_mask]
        selected_target_reg3d = target_reg3d[positive_mask]
        selected_references = references[positive_mask]
        selected_centers = projected_centers[positive_mask]
        selected_valid_3d = target_valid_3d[positive_mask]

        valid_2d = (
            torch.isfinite(source_boxes).all(dim=-1)
            & torch.isfinite(selected_target_boxes).all(dim=-1)
        )
        weights = _safe_truncated_regression_loss_weights(
            selected_centers,
            config=self.config,
            dtype=torch.float32,
        )
        valid_3d = (
            selected_valid_3d
            & torch.isfinite(source_reg3d).all(dim=-1)
            & torch.isfinite(selected_target_reg3d).all(dim=-1)
            & torch.isfinite(selected_references).all(dim=-1)
            & torch.isfinite(selected_centers).all(dim=-1)
            & torch.isfinite(weights)
        )
        normalizer, normalizer_2d, normalizer_3d = _distributed_normalizers(
            (positive_mask.sum(), valid_2d.sum(), valid_3d.sum()),
            device=pred_logits.device,
            dtype=torch.float32,
        ).unbind()

        targetness_mask = (
            valid_mask
            & torch.isfinite(pred_logits)
            & torch.isfinite(target_labels)
        )
        if torch.any(targetness_mask):
            loss_targetness = sigmoid_focal_loss(
                pred_logits[targetness_mask],
                target_labels[targetness_mask],
                alpha=float(self.config.focal_alpha),
                gamma=float(self.config.focal_gamma),
                reduction="sum",
            ) / normalizer
        else:
            loss_targetness = zero

        if torch.any(valid_2d):
            source_2d = source_boxes[valid_2d]
            target_2d = selected_target_boxes[valid_2d]
            loss_2d_l1 = (
                F.l1_loss(source_2d, target_2d, reduction="sum")
                / normalizer_2d
            )
            giou = generalized_box_iou(
                box_cxcywh_to_xyxy(source_2d),
                box_cxcywh_to_xyxy(target_2d),
            )
            loss_2d_giou = (1.0 - torch.diag(giou)).sum() / normalizer_2d
        else:
            loss_2d_l1 = zero
            loss_2d_giou = zero

        if torch.any(valid_3d):
            source_3d = source_reg3d[valid_3d]
            target_3d = selected_target_reg3d[valid_3d]
            reference_3d = selected_references[valid_3d]
            center_3d = selected_centers[valid_3d]
            weight_3d = weights[valid_3d]
            loss_delta_2d = _projected_center_loss(
                source_3d[:, :2],
                center_3d,
                normalizer_3d,
                reference_points=reference_3d,
                center_offset_asinh_scale=float(self.config.center_offset_asinh_scale),
                center_offset_asinh_clamp=float(self.config.center_offset_asinh_clamp),
                weight=weight_3d,
            )
            loss_depth3d = _depth_loss(
                source_3d[:, 2:3],
                target_3d[:, 2:3],
                normalizer_3d,
                depth_scale=float(self.config.depth_scale),
                weight=weight_3d,
            )
            loss_dim3d = _dimension_loss(
                source_3d[:, 3:6],
                target_3d[:, 3:6],
                normalizer_3d,
                dim_scale=float(self.config.dim_scale),
                weight=weight_3d,
            )
            loss_rot3d = _rotation_6d_loss(
                source_3d[:, 6:12],
                target_3d[:, 6:12],
                normalizer_3d,
                weight=weight_3d,
            )
        else:
            loss_delta_2d = zero
            loss_depth3d = zero
            loss_dim3d = zero
            loss_rot3d = zero

        return {
            "loss_dn_targetness": loss_targetness,
            "loss_dn_2d_l1": loss_2d_l1,
            "loss_dn_2d_giou": loss_2d_giou,
            "loss_dn_delta_2d": loss_delta_2d,
            "loss_dn_depth3d": loss_depth3d,
            "loss_dn_dim3d": loss_dim3d,
            "loss_dn_rot3d": loss_rot3d,
        }

    def aux_denoising_loss(
        self,
        aux_outputs: Any,
        sample_valid_mask: Optional[torch.Tensor],
        zero_like: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        zero = _zero_loss_like(zero_like)
        if not aux_outputs or float(self.config.aux_detection_loss_weight) == 0.0:
            return _zero_aux_denoising_losses(zero)

        totals = _zero_denoising_losses(zero)
        count = 0
        for layer in aux_outputs:
            current = self.denoising_loss(
                layer,
                sample_valid_mask=sample_valid_mask,
                zero_like=zero_like,
            )
            for key in totals:
                totals[key] = totals[key] + current[key]
            count += 1
        if count == 0:
            return _zero_aux_denoising_losses(zero)
        return {
            f"loss_aux_{key.removeprefix('loss_')}": value / float(count)
            for key, value in totals.items()
        }


def _select_output_batch(
    outputs: Mapping[str, torch.Tensor],
    indices: torch.Tensor,
) -> dict[str, torch.Tensor]:
    selected = {
        name: outputs[name].index_select(0, indices)
        for name in (
            "pred_target_logits",
            "pred_box2d",
            "pred_reg3d",
            "pred_reference_points",
        )
    }
    return selected


def _prediction_zero(outputs: Mapping[str, Any]) -> torch.Tensor:
    required = ("pred_target_logits", "pred_box2d", "pred_reg3d")
    missing = [name for name in required if not torch.is_tensor(outputs.get(name))]
    if missing:
        raise KeyError(f"WorldGround3D geometry outputs are missing tensor fields {missing}")
    return sum((_zero_loss_like(outputs[name]) for name in required), outputs[required[0]].new_zeros(()))


@torch.no_grad()
def _suppress_ignore_region_negatives(
    *,
    pred_boxes: torch.Tensor,
    target_labels: torch.Tensor,
    targets: Sequence[Mapping[str, torch.Tensor]],
    image_size: torch.Tensor,
    base_mask: torch.Tensor,
    iou_threshold: float,
) -> torch.Tensor:
    """Mask unmatched targetness negatives that overlap annotated ignore boxes."""

    if (
        pred_boxes.ndim != 3
        or int(pred_boxes.shape[-1]) != 4
        or target_labels.shape != pred_boxes.shape[:2]
        or base_mask.shape != pred_boxes.shape[:2]
        or len(targets) != int(pred_boxes.shape[0])
        or int(image_size.shape[0]) != int(pred_boxes.shape[0])
    ):
        raise ValueError("ignore-region inputs are not batch/query aligned")
    output_mask = base_mask.to(device=pred_boxes.device, dtype=torch.bool).clone()
    prediction_xyxy = box_cxcywh_to_xyxy(pred_boxes.float()).clamp(0.0, 1.0)
    for batch_idx, target in enumerate(targets):
        # Invalid samples/groups have no supervised negatives.  Do not parse
        # (and potentially reject) irrelevant ignore annotations for them.
        if not bool(output_mask[batch_idx].any().item()):
            continue
        ignore_raw = target.get("ignore_boxes2d_xyxy")
        if ignore_raw is None:
            continue
        ignore_boxes = torch.as_tensor(
            ignore_raw,
            device=pred_boxes.device,
            dtype=torch.float32,
        )
        if ignore_boxes.numel() == 0:
            continue
        if ignore_boxes.ndim != 2 or int(ignore_boxes.shape[-1]) != 4:
            raise ValueError(
                "ignore_boxes2d_xyxy must have shape [N,4], got "
                f"{tuple(ignore_boxes.shape)}"
            )
        normalized_ignore = normalize_xyxy_boxes(
            ignore_boxes,
            image_size[batch_idx].to(device=pred_boxes.device, dtype=torch.float32),
        ).clamp(0.0, 1.0)
        valid_ignore = torch.isfinite(normalized_ignore).all(dim=-1)
        valid_ignore &= normalized_ignore[:, 2] > normalized_ignore[:, 0]
        valid_ignore &= normalized_ignore[:, 3] > normalized_ignore[:, 1]
        normalized_ignore = normalized_ignore[valid_ignore]
        if normalized_ignore.numel() == 0:
            continue
        valid_predictions = torch.isfinite(prediction_xyxy[batch_idx]).all(dim=-1)
        if not torch.any(valid_predictions):
            continue
        iou = _pairwise_box_iou(
            prediction_xyxy[batch_idx][valid_predictions],
            normalized_ignore,
        )
        overlap = iou.amax(dim=-1) > float(iou_threshold)
        prediction_indices = valid_predictions.nonzero(as_tuple=False).flatten()
        ignored_indices = prediction_indices[overlap]
        if ignored_indices.numel() == 0:
            continue
        unmatched = target_labels[batch_idx, ignored_indices].eq(0.0)
        output_mask[batch_idx, ignored_indices[unmatched]] = False
    return output_mask


def _pairwise_box_iou(
    boxes1_xyxy: torch.Tensor,
    boxes2_xyxy: torch.Tensor,
) -> torch.Tensor:
    area1 = (
        (boxes1_xyxy[:, 2] - boxes1_xyxy[:, 0]).clamp_min(0.0)
        * (boxes1_xyxy[:, 3] - boxes1_xyxy[:, 1]).clamp_min(0.0)
    )
    area2 = (
        (boxes2_xyxy[:, 2] - boxes2_xyxy[:, 0]).clamp_min(0.0)
        * (boxes2_xyxy[:, 3] - boxes2_xyxy[:, 1]).clamp_min(0.0)
    )
    left_top = torch.maximum(boxes1_xyxy[:, None, :2], boxes2_xyxy[None, :, :2])
    right_bottom = torch.minimum(boxes1_xyxy[:, None, 2:], boxes2_xyxy[None, :, 2:])
    intersection_wh = (right_bottom - left_top).clamp_min(0.0)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    union = area1[:, None] + area2[None, :] - intersection
    return intersection / union.clamp_min(1e-7)


def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "none",
) -> torch.Tensor:
    inputs = inputs.float()
    targets = targets.to(device=inputs.device, dtype=torch.float32)
    probability = inputs.sigmoid()
    cross_entropy = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    probability_target = probability * targets + (1.0 - probability) * (1.0 - targets)
    loss = cross_entropy * (1.0 - probability_target).pow(float(gamma))
    if alpha >= 0.0:
        alpha_target = float(alpha) * targets + (1.0 - float(alpha)) * (1.0 - targets)
        loss = alpha_target * loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean()
    if reduction != "none":
        raise ValueError(f"unsupported focal-loss reduction {reduction!r}")
    return loss


def _component_l1_loss(
    source: torch.Tensor,
    target: torch.Tensor,
    normalizer: float | torch.Tensor,
    *,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    per_object = (source - target).abs().mean(dim=-1)
    if weight is not None:
        per_object = per_object * weight.to(
            device=per_object.device,
            dtype=per_object.dtype,
        )
    return per_object.sum() / normalizer


def _rotation_6d_loss(
    source: torch.Tensor,
    target: torch.Tensor,
    normalizer: float | torch.Tensor,
    *,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Stable chordal SO(3) loss after projecting continuous 6D codes."""

    source_matrix = rotation_6d_to_matrix(source)
    target_matrix = rotation_6d_to_matrix(target)
    # ||R1-R2||_F^2 / 4 == 1-cos(theta), bounded in [0,2].  Unlike acos,
    # this has no endpoint singularity and is zero exactly for equal rotations.
    per_object = 0.25 * (
        source_matrix - target_matrix
    ).square().sum(dim=(-2, -1))
    if weight is not None:
        per_object = per_object * weight.to(
            device=per_object.device,
            dtype=per_object.dtype,
        )
    return per_object.sum() / normalizer


def _projected_center_loss(
    source_delta: torch.Tensor,
    target_center: torch.Tensor,
    normalizer: float | torch.Tensor,
    *,
    reference_points: torch.Tensor,
    center_offset_asinh_scale: float,
    center_offset_asinh_clamp: float,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    source_center = reference_points.to(
        device=source_delta.device,
        dtype=source_delta.dtype,
    ) + decode_center_offset_asinh(
        source_delta,
        scale=center_offset_asinh_scale,
        clamp=center_offset_asinh_clamp,
    )
    per_object = (
        source_center
        - target_center.to(device=source_delta.device, dtype=source_delta.dtype)
    ).abs().sum(dim=-1)
    if weight is not None:
        per_object = per_object * weight.to(
            device=per_object.device,
            dtype=per_object.dtype,
        )
    return per_object.sum() / normalizer


def _depth_loss(
    source_log_depth: torch.Tensor,
    target_log_depth: torch.Tensor,
    normalizer: float | torch.Tensor,
    *,
    depth_scale: float,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    source_depth = torch.exp((source_log_depth / float(depth_scale)).clamp(-20.0, 20.0))
    target_depth = torch.exp((target_log_depth / float(depth_scale)).clamp(-20.0, 20.0))
    per_object = (source_depth - target_depth).abs().squeeze(-1)
    if weight is not None:
        per_object = per_object * weight.to(
            device=per_object.device,
            dtype=per_object.dtype,
        )
    return per_object.sum() / normalizer


def _dimension_loss(
    source_log_dimensions: torch.Tensor,
    target_log_dimensions: torch.Tensor,
    normalizer: float | torch.Tensor,
    *,
    dim_scale: float,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    source_dimensions = torch.exp(
        (source_log_dimensions / float(dim_scale)).clamp(-10.0, 10.0)
    )
    target_dimensions = torch.exp(
        (target_log_dimensions / float(dim_scale)).clamp(-10.0, 10.0)
    )
    relative = (
        (source_dimensions - target_dimensions).abs()
        / target_dimensions.detach().clamp_min(1e-6)
    )
    with torch.no_grad():
        compensation = (
            F.l1_loss(source_dimensions, target_dimensions)
            / relative.mean().clamp_min(1e-6)
        )
    per_object = (relative * compensation).sum(dim=-1)
    if weight is not None:
        per_object = per_object * weight.to(
            device=per_object.device,
            dtype=per_object.dtype,
        )
    return per_object.sum() / normalizer


def _distributed_normalizers(
    counts: Sequence[int | float | torch.Tensor],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reduce all data-dependent main-loss counts in one collective."""

    if not counts:
        raise ValueError("at least one normalizer count is required")
    local = torch.stack(
        [
            count.to(device=device, dtype=dtype).reshape(())
            if torch.is_tensor(count)
            else torch.as_tensor(float(count), device=device, dtype=dtype)
            for count in counts
        ]
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(local)
        local = local / float(torch.distributed.get_world_size())
    return local.clamp_min(1.0)


def _safe_truncated_regression_loss_weights(
    projected_center_norm: torch.Tensor,
    *,
    config: WorldGround3DGeometryConfig,
    dtype: torch.dtype,
) -> torch.Tensor:
    weights = projected_center_norm.new_ones(
        projected_center_norm.shape[:-1],
        dtype=dtype,
    )
    finite = torch.isfinite(projected_center_norm).all(dim=-1)
    if torch.any(finite):
        weights[finite] = _truncated_regression_loss_weights(
            projected_center_norm=projected_center_norm[finite],
            config=config,
            dtype=dtype,
        )
    return weights


def _truncated_regression_loss_weights(
    *,
    projected_center_norm: torch.Tensor,
    config: WorldGround3DGeometryConfig,
    dtype: torch.dtype,
) -> torch.Tensor:
    center = projected_center_norm.to(dtype=dtype)
    margin = float(config.truncated_center_outside_margin)
    outside = (
        (center[..., 0] < -margin)
        | (center[..., 0] > 1.0 + margin)
        | (center[..., 1] < -margin)
        | (center[..., 1] > 1.0 + margin)
    )
    full = torch.ones_like(outside, dtype=dtype)
    reduced = full.new_full(full.shape, float(config.truncated_regression_loss_weight))
    return torch.where(outside, reduced, full)


def _target_3d_valid_mask(
    target: Mapping[str, torch.Tensor],
    num_gt: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    mask = target.get("gt_3d_valid_mask")
    if mask is None:
        mask = target.get("valid3d_mask")
    if mask is None:
        return torch.ones(num_gt, dtype=torch.bool, device=device)
    mask = torch.as_tensor(mask, device=device, dtype=torch.bool).flatten()
    if int(mask.numel()) != int(num_gt):
        raise ValueError(
            "WorldGround3D geometry gt_3d_valid_mask length mismatch: "
            f"mask={int(mask.numel())}, num_gt={num_gt}"
        )
    return mask


def _sample_valid_mask(
    targets: Sequence[Mapping[str, torch.Tensor]],
    device: torch.device,
    *,
    sample_valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if sample_valid_mask is not None:
        mask = sample_valid_mask.to(device=device, dtype=torch.bool).flatten()
        if int(mask.numel()) != len(targets):
            raise ValueError(
                "sample_valid_mask batch mismatch: "
                f"mask={int(mask.numel())}, targets={len(targets)}"
            )
        return mask
    values = []
    for target in targets:
        target_valid = bool(target.get("valid", True))
        count = 0
        for key in (
            "gt_boxes2d_xyxy",
            "boxes2d_xyxy",
            "gt_boxes2d_cxcywh",
            "boxes2d_cxcywh",
        ):
            value = target.get(key)
            if value is not None:
                count = int(value.shape[0])
                break
        values.append(target_valid and count > 0)
    return torch.tensor(values, dtype=torch.bool, device=device)


def _validate_detection_batch_alignment(
    *,
    pred_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    pred_reg3d: torch.Tensor,
    reference_points: torch.Tensor,
    targets: Sequence[Mapping[str, torch.Tensor]],
    camera_intrinsics: torch.Tensor,
    image_size: torch.Tensor,
    sample_valid_mask: Optional[torch.Tensor],
    prediction_valid_mask: Optional[torch.Tensor],
) -> None:
    if pred_logits.ndim != 2:
        raise ValueError(f"pred_target_logits must be [B,Q], got {tuple(pred_logits.shape)}")
    batch_size, num_queries = map(int, pred_logits.shape)
    if pred_boxes.shape != (batch_size, num_queries, 4):
        raise ValueError(f"pred_box2d must be [B,Q,4], got {tuple(pred_boxes.shape)}")
    if pred_reg3d.shape != (batch_size, num_queries, 12):
        raise ValueError(f"pred_reg3d must be [B,Q,12], got {tuple(pred_reg3d.shape)}")
    if reference_points.shape != (batch_size, num_queries, 2):
        raise ValueError(
            "current one-stage references must be [B,Q,2], got "
            f"{tuple(reference_points.shape)}"
        )
    if len(targets) != batch_size:
        raise ValueError("WorldGround3D geometry target batch mismatch")
    if camera_intrinsics.shape != (batch_size, 3, 3):
        raise ValueError(
            "camera_intrinsics must be [B,3,3], got "
            f"{tuple(camera_intrinsics.shape)}"
        )
    if image_size.shape != (batch_size, 2):
        raise ValueError(f"image_size must be [B,2], got {tuple(image_size.shape)}")
    if sample_valid_mask is not None and int(sample_valid_mask.numel()) != batch_size:
        raise ValueError("sample_valid_mask batch mismatch")
    if prediction_valid_mask is not None and tuple(prediction_valid_mask.shape) != (
        batch_size,
        num_queries,
    ):
        raise ValueError(
            "prediction_valid_mask must be [B,Q], got "
            f"{tuple(prediction_valid_mask.shape)}"
        )


def _zero_loss_like(value: torch.Tensor) -> torch.Tensor:
    value = value.float()
    return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0).sum() * 0.0


def _zero_detection_losses(zero: torch.Tensor) -> dict[str, torch.Tensor]:
    return {key: zero for key in _MAIN_LOSS_KEYS}


def _zero_aux_detection_losses(zero: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        f"loss_aux_{key.removeprefix('loss_')}": zero
        for key in _MAIN_LOSS_KEYS
    }


def _zero_denoising_losses(zero: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        f"loss_dn_{key.removeprefix('loss_')}": zero
        for key in _MAIN_LOSS_KEYS
    }


def _zero_aux_denoising_losses(zero: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        f"loss_aux_dn_{key.removeprefix('loss_')}": zero
        for key in _MAIN_LOSS_KEYS
    }


def _loss_dict_to_fp32(
    losses: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {
        name: value.float() if torch.is_floating_point(value) else value
        for name, value in losses.items()
    }


def _assert_finite_loss_dict(losses: Mapping[str, torch.Tensor]) -> None:
    bad = [
        name
        for name, value in losses.items()
        if torch.is_floating_point(value) and not bool(torch.isfinite(value.detach()).all())
    ]
    if bad:
        raise FloatingPointError(
            "WorldGround3D geometry loss produced non-finite values: " + ", ".join(bad)
        )


__all__ = ["WorldGround3DGeometryLoss", "sigmoid_focal_loss"]
