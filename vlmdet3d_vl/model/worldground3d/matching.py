# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .geometry.losses import WorldGround3DGeometryLoss, _suppress_ignore_region_negatives


_DETECTION_LOSS_KEYS = (
    "loss_targetness",
    "loss_2d_l1",
    "loss_2d_giou",
    "loss_delta_2d",
    "loss_depth3d",
    "loss_dim3d",
    "loss_rot3d",
)

_LOSS_WEIGHTS = {
    "loss_targetness": "lambda_targetness",
    "loss_2d_l1": "lambda_2d_l1",
    "loss_2d_giou": "lambda_2d_giou",
    "loss_delta_2d": "lambda_delta_2d",
    "loss_depth3d": "lambda_depth3d",
    "loss_dim3d": "lambda_dim3d",
    "loss_rot3d": "lambda_rot3d",
}

_DENOISING_LOSS_KEYS = tuple(
    f"loss_dn_{name.removeprefix('loss_')}" for name in _DETECTION_LOSS_KEYS
)
_AUX_DENOISING_LOSS_KEYS = tuple(
    f"loss_aux_dn_{name.removeprefix('loss_')}" for name in _DETECTION_LOSS_KEYS
)

_PREDICTION_FIELDS = (
    "pred_target_logits",
    "pred_box2d",
    "pred_reg3d",
    "pred_reference_points",
)


@dataclass(frozen=True)
class GroupMatch:
    """One Hungarian assignment, with source indices in the padded query grid."""

    batch_index: int
    group_index: int
    source_indices: torch.Tensor
    target_indices: torch.Tensor

    def __post_init__(self) -> None:
        if self.source_indices.ndim != 1 or self.target_indices.ndim != 1:
            raise ValueError("GroupMatch indices must be one-dimensional")
        if self.source_indices.shape != self.target_indices.shape:
            raise ValueError("GroupMatch source and target indices must align")
        if self.source_indices.dtype != torch.long or self.target_indices.dtype != torch.long:
            raise TypeError("GroupMatch indices must use torch.long")


@dataclass(frozen=True)
class MatchBundle:
    """Final-layer shared geometry/text assignment and supervision masks.

    All dense masks use the padded ``[B,G,N]`` object-query layout.  A target
    index of ``-1`` denotes an unmatched query.  ``ignore_mask`` is true for
    padding, invalid samples/groups, non-finite predictions, and unmatched
    queries suppressed by geometry ignore regions.
    """

    matches: tuple[GroupMatch, ...]
    positive_mask: torch.Tensor
    matched_target_indices: torch.Tensor
    valid_unmatched_mask: torch.Tensor
    padding_mask: torch.Tensor
    ignore_mask: torch.Tensor
    query_valid_mask: torch.Tensor
    sample_valid_mask: torch.Tensor
    group_valid_mask: torch.Tensor
    # Populated only on request, from assignments already needed by the
    # auxiliary detection losses. Entries follow decoder execution order.
    auxiliary_bundles: tuple["MatchBundle", ...] = ()

    def __post_init__(self) -> None:
        shape = tuple(self.positive_mask.shape)
        if len(shape) != 3:
            raise ValueError(f"MatchBundle masks must be [B,G,N], got {shape}")
        for name in (
            "valid_unmatched_mask",
            "padding_mask",
            "ignore_mask",
            "query_valid_mask",
        ):
            value = getattr(self, name)
            if tuple(value.shape) != shape or value.dtype != torch.bool:
                raise ValueError(f"MatchBundle {name} must be bool with shape {shape}")
        if self.positive_mask.dtype != torch.bool:
            raise TypeError("MatchBundle positive_mask must be bool")
        if (
            tuple(self.matched_target_indices.shape) != shape
            or self.matched_target_indices.dtype != torch.long
        ):
            raise ValueError(
                "MatchBundle matched_target_indices must be long with shape "
                f"{shape}"
            )
        batch_size, num_groups, _ = shape
        if tuple(self.sample_valid_mask.shape) != (batch_size,):
            raise ValueError("MatchBundle sample_valid_mask must be [B]")
        if tuple(self.group_valid_mask.shape) != (batch_size, num_groups):
            raise ValueError("MatchBundle group_valid_mask must be [B,G]")
        if self.sample_valid_mask.dtype != torch.bool or self.group_valid_mask.dtype != torch.bool:
            raise TypeError("MatchBundle sample/group validity masks must be bool")
        if len(self.matches) != batch_size * num_groups:
            raise ValueError("MatchBundle must contain exactly one match for every B/G pair")
        expected = [(b, g) for b in range(batch_size) for g in range(num_groups)]
        actual = [(match.batch_index, match.group_index) for match in self.matches]
        if actual != expected:
            raise ValueError("MatchBundle matches must be ordered by batch then group")
        if torch.any(self.positive_mask & self.valid_unmatched_mask):
            raise ValueError("a query cannot be both positive and valid-unmatched")
        if torch.any((self.positive_mask | self.valid_unmatched_mask) & self.ignore_mask):
            raise ValueError("ignored queries cannot carry foreground labels")

    @property
    def batch_size(self) -> int:
        return int(self.positive_mask.shape[0])

    @property
    def num_groups(self) -> int:
        return int(self.positive_mask.shape[1])

    @property
    def num_queries(self) -> int:
        return int(self.positive_mask.shape[2])

    def entry(self, batch_index: int, group_index: int) -> GroupMatch:
        """Return the assignment for a particular sample and group."""

        if not 0 <= batch_index < self.batch_size:
            raise IndexError(f"batch index {batch_index} is out of range")
        if not 0 <= group_index < self.num_groups:
            raise IndexError(f"group index {group_index} is out of range")
        return self.matches[batch_index * self.num_groups + group_index]


@dataclass
class _LayerResult:
    group_losses: tuple[dict[str, torch.Tensor], ...]
    bundle: MatchBundle


class WorldGround3DDETRCriterion(nn.Module):
    def __init__(
        self,
        geometry_loss: WorldGround3DGeometryLoss,
        *,
        num_groups: int,
        extra_group_weight: float = 1.0,
        use_query_denoising: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(geometry_loss, WorldGround3DGeometryLoss):
            raise TypeError("geometry_loss must be a WorldGround3DGeometryLoss instance")
        if int(num_groups) <= 0:
            raise ValueError("num_groups must be positive")
        if float(extra_group_weight) < 0.0:
            raise ValueError("extra_group_weight must be non-negative")
        if int(num_groups) > 1 and bool(use_query_denoising):
            raise ValueError(
                "multi-group DETR and query denoising are mutually exclusive; set "
                "num_groups=1 or use_query_denoising=False"
            )
        self.geometry_loss = geometry_loss
        self.num_groups = int(num_groups)
        self.extra_group_weight = float(extra_group_weight)
        self.use_query_denoising = bool(use_query_denoising)

    @classmethod
    def from_config(
        cls,
        config: Any,
        geometry_loss: WorldGround3DGeometryLoss,
    ) -> "WorldGround3DDETRCriterion":

        return cls(
            geometry_loss,
            num_groups=1,
            extra_group_weight=1.0,
            use_query_denoising=bool(getattr(config, "use_query_denoising", False)),
        )

    def forward(
        self,
        outputs: Mapping[str, Any],
        targets: Sequence[Mapping[str, torch.Tensor]],
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
        *,
        object_query_padding_mask: torch.Tensor | None = None,
        sample_valid_mask: torch.Tensor | None = None,
        group_valid_mask: torch.Tensor | None = None,
        return_auxiliary_matches: bool = False,
    ) -> tuple[dict[str, torch.Tensor], MatchBundle]:
        """Return grouped geometry losses and the shared final match bundle."""

        if self.num_groups > 1 and any(
            name in outputs for name in ("dn_outputs", "dn_meta", "denoising_outputs")
        ):
            raise ValueError(
                "denoising outputs cannot be combined with multi-group DETR"
            )

        batch_size, num_groups, num_queries = _validate_group_outputs(
            outputs,
            expected_groups=self.num_groups,
        )
        device = outputs["pred_target_logits"].device
        if len(targets) != batch_size:
            raise ValueError(
                f"targets batch mismatch: expected {batch_size}, got {len(targets)}"
            )
        if tuple(camera_intrinsics.shape) != (batch_size, 3, 3):
            raise ValueError(
                "camera_intrinsics must be [B,3,3], got "
                f"{tuple(camera_intrinsics.shape)}"
            )
        if tuple(image_size.shape) != (batch_size, 2):
            raise ValueError(f"image_size must be [B,2], got {tuple(image_size.shape)}")

        if object_query_padding_mask is None:
            candidate = outputs.get("object_query_padding_mask")
            if candidate is None:
                candidate = outputs.get("object_padding_mask")
            object_query_padding_mask = candidate
        padding_mask = _normalize_padding_mask(
            object_query_padding_mask,
            batch_size=batch_size,
            num_groups=num_groups,
            num_queries=num_queries,
            device=device,
        )
        sample_mask = _normalize_sample_valid_mask(
            sample_valid_mask,
            targets=targets,
            device=device,
        )
        group_mask = _normalize_group_valid_mask(
            group_valid_mask,
            batch_size=batch_size,
            num_groups=num_groups,
            device=device,
        )

        final_result = self._compute_layer(
            outputs,
            targets=targets,
            camera_intrinsics=camera_intrinsics,
            image_size=image_size,
            padding_mask=padding_mask,
            sample_valid_mask=sample_mask,
            group_valid_mask=group_mask,
        )
        losses = self._summarize_layer(final_result.group_losses)

        aux_outputs = outputs.get("aux_outputs")
        auxiliary_bundles: list[MatchBundle] = []
        if aux_outputs:
            if not isinstance(aux_outputs, (tuple, list)):
                raise TypeError("aux_outputs must be a sequence of group-output mappings")
            aux_summaries: list[dict[str, torch.Tensor]] = []
            for layer in aux_outputs:
                _validate_group_outputs(layer, expected_groups=self.num_groups)
                layer_result = self._compute_layer(
                    layer,
                    targets=targets,
                    camera_intrinsics=camera_intrinsics,
                    image_size=image_size,
                    padding_mask=padding_mask,
                    sample_valid_mask=sample_mask,
                    group_valid_mask=group_mask,
                )
                aux_summaries.append(self._summarize_layer(layer_result.group_losses))
                if return_auxiliary_matches:
                    auxiliary_bundles.append(layer_result.bundle)
            aux_mean = _mean_loss_dicts(aux_summaries)
            for key in _DETECTION_LOSS_KEYS:
                suffix = key.removeprefix("loss_")
                losses[f"loss_aux_{suffix}"] = aux_mean[key]
                losses[f"loss_aux_o2m_{suffix}"] = aux_mean[f"loss_o2m_{suffix}"]
            losses["loss_aux_o2o"] = aux_mean["loss_o2o"]
            losses["loss_aux_o2m"] = aux_mean["loss_o2m"]
        else:
            zero = _prediction_zero(outputs)
            for key in _DETECTION_LOSS_KEYS:
                suffix = key.removeprefix("loss_")
                losses[f"loss_aux_{suffix}"] = zero
                losses[f"loss_aux_o2m_{suffix}"] = zero
            losses["loss_aux_o2o"] = zero
            losses["loss_aux_o2m"] = zero

        aux_weight = float(getattr(self.geometry_loss.config, "aux_detection_loss_weight", 0.0))
        dn_losses, aux_dn_losses = self._compute_denoising_losses(
            outputs,
            sample_valid_mask=sample_mask,
        )
        losses.update(dn_losses)
        losses.update(aux_dn_losses)
        denoising_weight = float(
            getattr(self.geometry_loss.config, "lambda_denoising", 0.0)
        )
        losses["loss_denoising"] = denoising_weight * _weighted_denoising_loss(
            dn_losses,
            config=self.geometry_loss.config,
        )
        losses["loss_aux_denoising"] = (
            aux_weight
            * denoising_weight
            * _weighted_aux_denoising_loss(
                aux_dn_losses,
                config=self.geometry_loss.config,
            )
        )
        losses["loss_detr_total"] = (
            losses["loss_o2o"]
            + self.extra_group_weight * losses["loss_o2m"]
            + aux_weight
            * (
                losses["loss_aux_o2o"]
                + self.extra_group_weight * losses["loss_aux_o2m"]
            )
            + losses["loss_denoising"]
            + losses["loss_aux_denoising"]
        )
        # Alias used by existing model wrappers that expect one geometry total.
        losses["loss_geometry"] = losses["loss_detr_total"]
        losses = {name: value.float() for name, value in losses.items()}
        bad = [
            name
            for name, value in losses.items()
            if not bool(torch.isfinite(value.detach()).all())
        ]
        if bad:
            raise FloatingPointError(
                "WorldGround3D DETR criterion produced non-finite losses: " + ", ".join(bad)
            )
        bundle = final_result.bundle
        if return_auxiliary_matches:
            bundle = replace(bundle, auxiliary_bundles=tuple(auxiliary_bundles))
        return losses, bundle

    def _compute_denoising_losses(
        self,
        outputs: Mapping[str, Any],
        *,
        sample_valid_mask: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Apply direct DN reconstruction losses using foreground logits."""

        mapped = _as_geometry_denoising_outputs(outputs)
        raw = self.geometry_loss.denoising_loss(
            mapped,
            sample_valid_mask=sample_valid_mask,
            zero_like=outputs["pred_target_logits"],
        )
        dn_graph_zero = _denoising_prediction_zero(outputs)
        renamed = {
            name: value + dn_graph_zero
            for name, value in raw.items()
        }
        auxiliary = outputs.get("aux_outputs")
        mapped_aux = (
            tuple(_as_geometry_denoising_outputs(layer) for layer in auxiliary)
            if auxiliary
            else ()
        )
        raw_aux = self.geometry_loss.aux_denoising_loss(
            mapped_aux,
            sample_valid_mask=sample_valid_mask,
            zero_like=outputs["pred_target_logits"],
        )
        aux_graph_zero = sum(
            (_denoising_prediction_zero(layer) for layer in auxiliary or ()),
            dn_graph_zero.new_zeros(()),
        )
        renamed_aux = {
            name: value + aux_graph_zero
            for name, value in raw_aux.items()
        }
        return renamed, renamed_aux

    def _compute_layer(
        self,
        outputs: Mapping[str, torch.Tensor],
        *,
        targets: Sequence[Mapping[str, torch.Tensor]],
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
        padding_mask: torch.Tensor,
        sample_valid_mask: torch.Tensor,
        group_valid_mask: torch.Tensor,
    ) -> _LayerResult:
        batch_size, num_groups, num_queries = map(
            int, outputs["pred_target_logits"].shape
        )
        device = outputs["pred_target_logits"].device
        finite_mask = _finite_prediction_mask(outputs)
        query_valid = (
            ~padding_mask
            & sample_valid_mask[:, None, None]
            & group_valid_mask[:, :, None]
        )
        _raise_on_nonfinite_active_predictions(
            outputs,
            active_mask=query_valid,
            finite_mask=finite_mask,
        )

        positive_mask = torch.zeros(
            (batch_size, num_groups, num_queries),
            dtype=torch.bool,
            device=device,
        )
        matched_targets = torch.full(
            (batch_size, num_groups, num_queries),
            -1,
            dtype=torch.long,
            device=device,
        )
        # Invalid and padded entries start ignored.  Ignore-region negatives are
        # added below after matching, using the same helper as geometry loss.
        ignore_mask = ~query_valid
        matches_by_pair: dict[tuple[int, int], GroupMatch] = {}
        losses_by_group: list[dict[str, torch.Tensor]] = []

        for group_index in range(num_groups):
            compact, original_indices, compact_valid_mask = _compact_group_outputs(
                outputs,
                query_valid[:, group_index],
                group_index=group_index,
            )
            active_samples = sample_valid_mask & group_valid_mask[:, group_index]
            local_matches_by_batch: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            criterion_indices: list[tuple[torch.Tensor, torch.Tensor]] = []
            batched_matches = None
            if (
                bool(compact_valid_mask.all())
                and bool(active_samples.all())
                and not any(t.get("matching_mode") == "prompt_order" for t in targets)
            ):
                batched_matches = self.geometry_loss.matcher(
                    _as_geometry_loss_outputs(compact),
                    targets,
                    camera_intrinsics,
                    image_size,
                )

            for batch_index in range(batch_size):
                local_query_count = int(original_indices[batch_index].numel())
                empty = torch.empty(0, dtype=torch.long, device=device)
                if bool(active_samples[batch_index]) and local_query_count:
                    sample_output = _as_geometry_loss_outputs(
                        {
                            name: compact[name][
                                batch_index : batch_index + 1, :local_query_count
                            ]
                            for name in _PREDICTION_FIELDS
                        }
                    )
                    if batched_matches is not None:
                        source, target = batched_matches[batch_index]
                    elif targets[batch_index].get("matching_mode") == "prompt_order":
                        count = len(targets[batch_index]["gt_boxes2d_xyxy"])
                        if count != local_query_count:
                            raise ValueError('visual prompt queries and ordered targets are misaligned')
                        source = target = torch.arange(count, device=device)
                    else:
                        source, target = self.geometry_loss.matcher(
                            sample_output,
                            [targets[batch_index]],
                            camera_intrinsics[batch_index : batch_index + 1],
                            image_size[batch_index : batch_index + 1],
                        )[0]
                    source = source.to(device=device, dtype=torch.long)
                    target = target.to(device=device, dtype=torch.long)
                else:
                    source, target = empty, empty
                local_matches_by_batch[batch_index] = (source, target)
                if bool(active_samples[batch_index]):
                    criterion_indices.append((source, target))

                global_source = (
                    original_indices[batch_index].index_select(0, source)
                    if source.numel()
                    else empty
                )
                if global_source.numel():
                    positive_mask[batch_index, group_index, global_source] = True
                    matched_targets[batch_index, group_index, global_source] = target
                matches_by_pair[(batch_index, group_index)] = GroupMatch(
                    batch_index=batch_index,
                    group_index=group_index,
                    source_indices=global_source,
                    target_indices=target,
                )

            raw_group_loss = self.geometry_loss.detection_loss(
                _as_geometry_loss_outputs(compact),
                targets=targets,
                camera_intrinsics=camera_intrinsics,
                image_size=image_size,
                sample_valid_mask=active_samples,
                prediction_valid_mask=compact_valid_mask,
                indices=criterion_indices,
            )
            group_loss = dict(raw_group_loss)
            losses_by_group.append(group_loss)

            max_compact_queries = int(compact["pred_target_logits"].shape[1])
            if max_compact_queries:
                target_labels = torch.zeros(
                    (batch_size, max_compact_queries),
                    dtype=compact["pred_target_logits"].dtype,
                    device=device,
                )
                for batch_index, (source, _) in local_matches_by_batch.items():
                    if source.numel():
                        target_labels[batch_index, source] = 1.0
                supervision_mask = _suppress_ignore_region_negatives(
                    pred_boxes=compact["pred_box2d"],
                    target_labels=target_labels,
                    targets=targets,
                    image_size=image_size,
                    base_mask=(
                        compact_valid_mask
                        & torch.isfinite(compact["pred_target_logits"])
                        & active_samples[:, None]
                    ),
                    iou_threshold=float(self.geometry_loss.config.ignore_box_iou_threshold),
                )
                for batch_index, global_indices in enumerate(original_indices):
                    count = int(global_indices.numel())
                    if count:
                        ignored_local = ~supervision_mask[batch_index, :count]
                        ignore_mask[
                            batch_index,
                            group_index,
                            global_indices[ignored_local],
                        ] = True

        ordered_matches = tuple(
            matches_by_pair[(batch_index, group_index)]
            for batch_index in range(batch_size)
            for group_index in range(num_groups)
        )
        valid_unmatched = query_valid & ~positive_mask & ~ignore_mask
        bundle = MatchBundle(
            matches=ordered_matches,
            positive_mask=positive_mask,
            matched_target_indices=matched_targets,
            valid_unmatched_mask=valid_unmatched,
            padding_mask=padding_mask,
            ignore_mask=ignore_mask,
            query_valid_mask=query_valid,
            sample_valid_mask=sample_valid_mask,
            group_valid_mask=group_valid_mask,
        )
        return _LayerResult(group_losses=tuple(losses_by_group), bundle=bundle)

    def _summarize_layer(
        self,
        group_losses: Sequence[Mapping[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        if len(group_losses) != self.num_groups:
            raise ValueError("group loss count does not match configured groups")
        primary = dict(group_losses[0])
        if len(group_losses) > 1:
            extra = {
                key: torch.stack([loss[key] for loss in group_losses[1:]]).mean()
                for key in _DETECTION_LOSS_KEYS
            }
        else:
            zero = next(iter(primary.values())) * 0.0
            extra = {key: zero for key in _DETECTION_LOSS_KEYS}

        output = {key: primary[key] for key in _DETECTION_LOSS_KEYS}
        for key in _DETECTION_LOSS_KEYS:
            output[f"loss_o2m_{key.removeprefix('loss_')}"] = extra[key]
        output["loss_o2o"] = _weighted_geometry_loss(
            primary,
            config=self.geometry_loss.config,
        )
        output["loss_o2m"] = _weighted_geometry_loss(
            extra,
            config=self.geometry_loss.config,
        )
        return output


def _as_geometry_loss_outputs(
    outputs: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Select the fields consumed by the class-agnostic matcher/criterion."""

    return {
        "pred_target_logits": outputs["pred_target_logits"],
        "pred_box2d": outputs["pred_box2d"],
        "pred_reg3d": outputs["pred_reg3d"],
        "pred_reference_points": outputs["pred_reference_points"],
    }


def _as_geometry_denoising_outputs(outputs: Mapping[str, Any]) -> dict[str, Any]:
    """Select DN fields consumed by the class-agnostic criterion."""

    dn_outputs = outputs.get("dn_outputs")
    dn_meta = outputs.get("dn_meta")
    if not isinstance(dn_outputs, Mapping) or not isinstance(dn_meta, Mapping):
        return {}
    required = ("pred_target_logits", "pred_box2d", "pred_reg3d")
    missing = [name for name in required if not torch.is_tensor(dn_outputs.get(name))]
    if missing:
        raise KeyError(f"DN outputs are missing tensor fields {missing}")
    mapped_dn = {
        "pred_target_logits": dn_outputs["pred_target_logits"],
        "pred_box2d": dn_outputs["pred_box2d"],
        "pred_reg3d": dn_outputs["pred_reg3d"],
    }
    for name in ("pred_reference_points", "pred_reg3d_reference_points"):
        value = dn_outputs.get(name)
        if torch.is_tensor(value):
            mapped_dn[name] = value
    return {"dn_outputs": mapped_dn, "dn_meta": dn_meta}


def _denoising_prediction_zero(outputs: Mapping[str, Any]) -> torch.Tensor:
    """Attach every DN prediction branch even when its configured weight is zero."""

    base = (
        torch.nan_to_num(
            outputs["pred_target_logits"].float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).sum()
        * 0.0
    )
    dn_outputs = outputs.get("dn_outputs")
    if not isinstance(dn_outputs, Mapping):
        return base
    for value in dn_outputs.values():
        if torch.is_tensor(value) and torch.is_floating_point(value):
            base = base + torch.nan_to_num(
                value.float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).sum() * 0.0
    return base


def _validate_group_outputs(
    outputs: Mapping[str, Any],
    *,
    expected_groups: int,
) -> tuple[int, int, int]:
    missing = [name for name in _PREDICTION_FIELDS if not torch.is_tensor(outputs.get(name))]
    if missing:
        raise KeyError(f"Group-DETR outputs are missing tensor fields {missing}")
    logits = outputs["pred_target_logits"]
    if logits.ndim != 3:
        raise ValueError(
            "pred_target_logits must be [B,G,N], got " f"{tuple(logits.shape)}"
        )
    batch_size, num_groups, num_queries = map(int, logits.shape)
    if num_groups != int(expected_groups):
        raise ValueError(
            f"configured for {expected_groups} groups, predictions contain {num_groups}"
        )
    expected = {
        "pred_box2d": (batch_size, num_groups, num_queries, 4),
        "pred_reg3d": (batch_size, num_groups, num_queries, 12),
        "pred_reference_points": (batch_size, num_groups, num_queries, 2),
    }
    for name, shape in expected.items():
        if tuple(outputs[name].shape) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(outputs[name].shape)}")
        if outputs[name].device != logits.device:
            raise ValueError("all Group-DETR predictions must be on one device")
    return batch_size, num_groups, num_queries


def _finite_prediction_mask(outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    finite = torch.isfinite(outputs["pred_target_logits"])
    for name in ("pred_box2d", "pred_reg3d", "pred_reference_points"):
        finite = finite & torch.isfinite(outputs[name]).all(dim=-1)
    return finite


def _raise_on_nonfinite_active_predictions(
    outputs: Mapping[str, torch.Tensor],
    *,
    active_mask: torch.Tensor,
    finite_mask: torch.Tensor,
) -> None:
    invalid = active_mask & ~finite_mask
    if not bool(invalid.any().item()):
        return
    counts: list[str] = []
    for name in _PREDICTION_FIELDS:
        value_finite = torch.isfinite(outputs[name])
        if value_finite.ndim == active_mask.ndim + 1:
            value_finite = value_finite.all(dim=-1)
        count = int((active_mask & ~value_finite).sum().item())
        if count:
            counts.append(f"{name}={count}")
    raise FloatingPointError(
        "non-finite prediction on an active WorldGround3D query: " + ", ".join(counts)
    )


def _normalize_padding_mask(
    mask: torch.Tensor | None,
    *,
    batch_size: int,
    num_groups: int,
    num_queries: int,
    device: torch.device,
) -> torch.Tensor:
    if mask is None:
        return torch.zeros(
            (batch_size, num_groups, num_queries),
            dtype=torch.bool,
            device=device,
        )
    mask = torch.as_tensor(mask, device=device, dtype=torch.bool)
    if tuple(mask.shape) == (batch_size, num_queries):
        return mask[:, None, :].expand(-1, num_groups, -1)
    if tuple(mask.shape) == (batch_size, num_groups, num_queries):
        return mask
    raise ValueError(
        "object_query_padding_mask must be [B,N] or [B,G,N], got "
        f"{tuple(mask.shape)}"
    )


def _normalize_sample_valid_mask(
    mask: torch.Tensor | None,
    *,
    targets: Sequence[Mapping[str, torch.Tensor]],
    device: torch.device,
) -> torch.Tensor:
    if mask is None:
        # An explicitly valid empty-GT sample remains active so every real
        # query receives a negative foreground-classification label.
        values = [bool(target.get("valid", True)) for target in targets]
        return torch.tensor(values, dtype=torch.bool, device=device)
    normalized = torch.as_tensor(mask, device=device, dtype=torch.bool).flatten()
    if int(normalized.numel()) != len(targets):
        raise ValueError(
            f"sample_valid_mask must contain {len(targets)} values, got "
            f"{int(normalized.numel())}"
        )
    return normalized


def _normalize_group_valid_mask(
    mask: torch.Tensor | None,
    *,
    batch_size: int,
    num_groups: int,
    device: torch.device,
) -> torch.Tensor:
    if mask is None:
        return torch.ones((batch_size, num_groups), dtype=torch.bool, device=device)
    normalized = torch.as_tensor(mask, device=device, dtype=torch.bool)
    if tuple(normalized.shape) == (num_groups,):
        return normalized[None, :].expand(batch_size, -1)
    if tuple(normalized.shape) != (batch_size, num_groups):
        raise ValueError(
            f"group_valid_mask must be [G] or [B,G], got {tuple(normalized.shape)}"
        )
    return normalized


def _compact_group_outputs(
    outputs: Mapping[str, torch.Tensor],
    valid_mask: torch.Tensor,
    *,
    group_index: int,
) -> tuple[
    dict[str, torch.Tensor],
    tuple[torch.Tensor, ...],
    torch.Tensor,
]:
    """Slice valid queries, using zero padding plus an explicit validity mask."""

    if bool(valid_mask.all()):
        indices = torch.arange(valid_mask.shape[1], device=valid_mask.device)
        return (
            {name: outputs[name][:, group_index] for name in _PREDICTION_FIELDS},
            tuple(indices for _ in range(valid_mask.shape[0])),
            valid_mask,
        )

    original_indices = tuple(
        valid_mask[batch_index].nonzero(as_tuple=False).flatten()
        for batch_index in range(int(valid_mask.shape[0]))
    )
    max_queries = max((int(value.numel()) for value in original_indices), default=0)
    compact_valid_mask = torch.zeros(
        (int(valid_mask.shape[0]), max_queries),
        dtype=torch.bool,
        device=valid_mask.device,
    )
    for batch_index, indices in enumerate(original_indices):
        compact_valid_mask[batch_index, : int(indices.numel())] = True
    compact: dict[str, torch.Tensor] = {}
    for name in _PREDICTION_FIELDS:
        rows: list[torch.Tensor] = []
        for batch_index, indices in enumerate(original_indices):
            selected = outputs[name][batch_index, group_index].index_select(0, indices)
            pad_count = max_queries - int(selected.shape[0])
            if pad_count:
                padding_shape = (pad_count,) + tuple(selected.shape[1:])
                selected = torch.cat(
                    (selected, selected.new_zeros(padding_shape)),
                    dim=0,
                )
            rows.append(selected)
        compact[name] = torch.stack(rows, dim=0)
    return compact, original_indices, compact_valid_mask


def _weighted_geometry_loss(
    losses: Mapping[str, torch.Tensor],
    *,
    config: Any,
) -> torch.Tensor:
    first = losses[_DETECTION_LOSS_KEYS[0]]
    total = first.new_zeros(())
    for key in _DETECTION_LOSS_KEYS:
        total = total + float(getattr(config, _LOSS_WEIGHTS[key])) * losses[key]
    return total


def _weighted_denoising_loss(
    losses: Mapping[str, torch.Tensor],
    *,
    config: Any,
) -> torch.Tensor:
    first = losses[_DENOISING_LOSS_KEYS[0]]
    total = first.new_zeros(())
    for detection_key, denoising_key in zip(
        _DETECTION_LOSS_KEYS,
        _DENOISING_LOSS_KEYS,
    ):
        total = total + float(getattr(config, _LOSS_WEIGHTS[detection_key])) * losses[
            denoising_key
        ]
    return total


def _weighted_aux_denoising_loss(
    losses: Mapping[str, torch.Tensor],
    *,
    config: Any,
) -> torch.Tensor:
    first = losses[_AUX_DENOISING_LOSS_KEYS[0]]
    total = first.new_zeros(())
    for detection_key, denoising_key in zip(
        _DETECTION_LOSS_KEYS,
        _AUX_DENOISING_LOSS_KEYS,
    ):
        total = total + float(getattr(config, _LOSS_WEIGHTS[detection_key])) * losses[
            denoising_key
        ]
    return total


def _mean_loss_dicts(
    losses: Sequence[Mapping[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    if not losses:
        raise ValueError("cannot average an empty loss sequence")
    return {
        key: torch.stack([layer[key] for layer in losses]).mean()
        for key in losses[0]
    }


def _prediction_zero(outputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
    zero = outputs["pred_target_logits"].new_zeros((), dtype=torch.float32)
    for name in ("pred_target_logits", "pred_box2d", "pred_reg3d"):
        value = outputs[name].float()
        zero = zero + torch.nan_to_num(
            value,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).sum() * 0.0
    return zero


__all__ = ["WorldGround3DDETRCriterion", "GroupMatch", "MatchBundle"]
