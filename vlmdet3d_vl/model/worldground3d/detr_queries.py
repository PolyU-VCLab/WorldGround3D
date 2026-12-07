# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .geometry.box_coder import Box3DCoder, target_projected_centers_norm
from .geometry.dn_utils import (
    build_attention_mask as _build_denoising_self_attention_mask,
    fourier_encode as _fourier_encode_values,
    jitter_points as _jitter_denoising_points,
    num_negative_slots as _num_dn_negative_slots,
    sample_valid_mask as _dn_sample_valid_mask,
    target_3d_valid_mask as _target_3d_valid_mask_for_denoising,
    target_len as _target_len_for_denoising,
)
from .geometry.utils import (
    MLP,
    box_cxcywh_to_xyxy,
    normalize_image_size,
    normalize_xyxy_boxes,
)


@dataclass(frozen=True)
class DETRQueryBatch:
    """One padded ``[DN | matching]`` query sequence.

    ``padding_mask`` and ``self_attention_mask`` follow PyTorch attention
    semantics: ``True`` means padded/blocked.  Denoising metadata is present
    only for a train-time DN sequence, including the all-padding dummy used by
    an empty-GT batch.
    """

    queries: torch.Tensor
    padding_mask: torch.Tensor
    reference_points: torch.Tensor
    self_attention_mask: torch.Tensor
    num_matching_queries: int
    num_denoising_queries: int
    dn_meta: dict[str, Any] | None

    def __post_init__(self) -> None:
        if self.queries.ndim != 3:
            raise ValueError("queries must have shape [B,Q,C]")
        batch_size, query_count = map(int, self.queries.shape[:2])
        if tuple(self.padding_mask.shape) != (batch_size, query_count):
            raise ValueError("padding_mask must align with queries")
        if self.padding_mask.dtype != torch.bool:
            raise TypeError("padding_mask must be bool")
        if tuple(self.reference_points.shape) != (batch_size, query_count, 2):
            raise ValueError("reference_points must have shape [B,Q,2]")
        if tuple(self.self_attention_mask.shape) != (query_count, query_count):
            raise ValueError("self_attention_mask must have shape [Q,Q]")
        if self.self_attention_mask.dtype != torch.bool:
            raise TypeError("self_attention_mask must be bool")
        matching = int(self.num_matching_queries)
        denoising = int(self.num_denoising_queries)
        if matching < 0 or denoising < 0 or matching + denoising != query_count:
            raise ValueError("matching and denoising counts must partition queries")
        if denoising == 0 and self.dn_meta is not None:
            raise ValueError("dn_meta requires at least one denoising query")
        if denoising > 0 and self.dn_meta is None:
            raise ValueError("denoising queries require dn_meta")


class DETRQueryBuilder(nn.Module):
    """Build shared learned matching queries plus Grounding-DINO-style DN.

    Matching query content and reference points are learned tables shared by
    every image.  DN content uses one shared vector for every positive,
    negative, group, and batch row; only its noisy point reference differs.
    Consequently no positive/negative identity or token-count-dependent lookup
    can leak into a denoising query.
    """

    def __init__(
        self,
        width: int,
        num_detection_queries: int,
        box_coder: Box3DCoder,
        detection_point_num_frequencies: int = 8,
        use_query_denoising: bool = True,
        dn_groups: int = 5,
        dn_max_queries: int = 128,
        dn_negative_ratio: float = 1.0,
        dn_box_noise_scale: float = 1.0,
        dn_negative_box_noise_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if int(width) <= 0:
            raise ValueError("width must be positive")
        if int(num_detection_queries) <= 0:
            raise ValueError("num_detection_queries must be positive")
        if not isinstance(box_coder, Box3DCoder):
            raise TypeError("box_coder must be a Box3DCoder")
        if int(detection_point_num_frequencies) < 0:
            raise ValueError("detection_point_num_frequencies must be non-negative")
        if int(dn_groups) < 0 or (
            bool(use_query_denoising) and int(dn_groups) == 0
        ):
            raise ValueError(
                "dn_groups must be positive when query denoising is enabled"
            )
        if int(dn_max_queries) < 0:
            raise ValueError("dn_max_queries must be non-negative")
        for name, value in (
            ("dn_negative_ratio", dn_negative_ratio),
            ("dn_box_noise_scale", dn_box_noise_scale),
            ("dn_negative_box_noise_scale", dn_negative_box_noise_scale),
        ):
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")

        self.width = int(width)
        self.num_detection_queries = int(num_detection_queries)
        self.box_coder = box_coder
        self.detection_point_num_frequencies = int(
            detection_point_num_frequencies
        )
        self.use_query_denoising = bool(use_query_denoising)
        self.dn_groups = int(dn_groups)
        self.dn_max_queries = int(dn_max_queries)
        self.dn_negative_ratio = float(dn_negative_ratio)
        self.dn_box_noise_scale = float(dn_box_noise_scale)
        self.dn_negative_box_noise_scale = float(
            dn_negative_box_noise_scale
        )

        encoded_width = 2 * (2 * self.detection_point_num_frequencies + 1)
        self.matching_query_table = nn.Parameter(
            torch.empty(self.num_detection_queries, self.width)
        )
        self.matching_reference_logits = nn.Parameter(
            torch.empty(self.num_detection_queries, 2)
        )
        self.matching_point_projection = MLP(
            encoded_width,
            self.width,
            self.width,
            2,
        )
        self.dn_content_embedding = nn.Parameter(torch.empty(self.width))
        self.dn_point_projection = MLP(
            encoded_width,
            self.width,
            self.width,
            2,
        )
        self.reset_parameters()
        if not self.use_query_denoising:
            self.dn_content_embedding.requires_grad_(False)
            self.dn_point_projection.requires_grad_(False)

    def reset_parameters(self) -> None:
        nn.init.normal_(self.matching_query_table, mean=0.0, std=0.02)
        nn.init.normal_(self.dn_content_embedding, mean=0.0, std=0.02)
        with torch.no_grad():
            points = torch.empty_like(self.matching_reference_logits).uniform_(
                1e-4,
                1.0 - 1e-4,
            )
            self.matching_reference_logits.copy_(
                torch.log(points / (1.0 - points))
            )
        for projection in (
            self.matching_point_projection,
            self.dn_point_projection,
        ):
            for module in projection.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def forward(
        self,
        batch_size: int,
        targets: Sequence[Mapping[str, torch.Tensor]] | None = None,
        camera_intrinsics: torch.Tensor | None = None,
        image_size: torch.Tensor | None = None,
        sample_valid_mask: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        visual_prompt_points: torch.Tensor | None = None,
        visual_prompt_mask: torch.Tensor | None = None,
    ) -> DETRQueryBatch:
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        parameter = self.matching_query_table
        resolved_device = parameter.device if device is None else torch.device(device)
        if resolved_device != parameter.device:
            raise ValueError(
                "DETRQueryBuilder parameters and requested device must match; "
                "move the module before calling forward"
            )
        resolved_dtype = parameter.dtype if dtype is None else dtype
        if not isinstance(resolved_dtype, torch.dtype) or not torch.empty(
            (), dtype=resolved_dtype
        ).is_floating_point():
            raise TypeError("dtype must be a floating-point torch dtype")

        matching_queries, matching_references = self._matching_queries(
            batch_size=batch_size,
            dtype=resolved_dtype,
        )
        matching_count = self.num_detection_queries
        visual_rows = torch.zeros(batch_size, dtype=torch.bool, device=resolved_device)
        matching_padding = torch.zeros((batch_size, matching_count), dtype=torch.bool, device=resolved_device)
        if visual_prompt_points is not None:
            points = torch.as_tensor(visual_prompt_points, device=resolved_device, dtype=torch.float32)
            mask = torch.as_tensor(visual_prompt_mask, device=resolved_device, dtype=torch.bool)
            if (points.ndim != 3 or points.shape[0] != batch_size or points.shape[-1] != 2
                    or mask.shape != points.shape[:2]):
                raise ValueError('visual prompt points/mask must be [B,N,2] and [B,N]')
            lengths = mask.sum(-1)
            if bool((lengths > 100).any()) or not torch.equal(mask, torch.arange(mask.shape[1], device=resolved_device)[None] < lengths[:, None]):
                raise ValueError('visual prompts must be a contiguous prefix of at most 100 queries')
            if not bool(torch.isfinite(points[mask]).all()) or bool(((points[mask] < 0) | (points[mask] > 1)).any()):
                raise ValueError('visual prompt anchors must be finite normalized coordinates')
            visual_rows = lengths > 0
            if bool(visual_rows.any()):
                matching_count = int(lengths.max()) if bool(visual_rows.all()) else max(self.num_detection_queries, int(lengths.max()))
                queries = matching_queries.new_zeros(batch_size, matching_count, self.width)
                references = matching_references.new_full((batch_size, matching_count, 2), .5)
                matching_padding = torch.ones((batch_size, matching_count), dtype=torch.bool, device=resolved_device)
                if bool((~visual_rows).any()):
                    queries[~visual_rows, :self.num_detection_queries] = matching_queries[~visual_rows]
                    references[~visual_rows, :self.num_detection_queries] = matching_references[~visual_rows]
                    matching_padding[~visual_rows, :self.num_detection_queries] = False
                # Only geometry initializes visual queries. No slot/ID/width/height embedding.
                for row in visual_rows.nonzero(as_tuple=False).flatten().tolist():
                    count = int(lengths[row])
                    reference = points[row, :count]
                    encoded = _fourier_encode_values(reference, num_frequencies=self.detection_point_num_frequencies)
                    queries[row, :count] = self.matching_point_projection(encoded.to(parameter.dtype)).to(resolved_dtype)
                    references[row, :count] = reference
                    matching_padding[row, :count] = False
                matching_queries, matching_references = queries, references
                if self.training and bool(visual_rows.all()):
                    # Keep distributed optimizer hooks aligned without creating
                    # any category or DN query in a visual-only batch.
                    matching_queries = matching_queries + sum(p.sum() * 0 for p in self.parameters() if p.requires_grad)
        build_dn = (
            self.training
            and self.use_query_denoising
            and targets is not None
            and not bool(visual_rows.all())
        )
        if not build_dn:
            padding_mask = matching_padding
            self_attention_mask = torch.zeros(
                (matching_count, matching_count),
                device=resolved_device,
                dtype=torch.bool,
            )
            return DETRQueryBatch(
                queries=matching_queries,
                padding_mask=padding_mask,
                reference_points=matching_references,
                self_attention_mask=self_attention_mask,
                num_matching_queries=matching_count,
                num_denoising_queries=0,
                dn_meta=None,
            )

        if len(targets) != batch_size:
            raise ValueError(
                f"targets batch mismatch: expected {batch_size}, got {len(targets)}"
            )
        if camera_intrinsics is None or image_size is None:
            raise ValueError(
                "train-time query denoising requires camera_intrinsics and image_size"
            )
        dn_meta = self._build_denoising_queries(
            batch_size=batch_size,
            targets=targets,
            camera_intrinsics=camera_intrinsics,
            image_size=image_size,
            sample_valid_mask=(~visual_rows if sample_valid_mask is None else torch.as_tensor(sample_valid_mask, device=resolved_device, dtype=torch.bool) & ~visual_rows),
            dtype=resolved_dtype,
            num_matching_queries=matching_count,
        )
        dn_queries = dn_meta["queries"]
        dn_references = dn_meta["reference_points"]
        dn_size = int(dn_meta["num_denoising_queries"])
        queries = torch.cat((dn_queries, matching_queries), dim=1)
        references = torch.cat((dn_references, matching_references), dim=1)
        padding_mask = dn_meta["query_key_padding_mask"]
        padding_mask[:, dn_size:] = matching_padding
        self_attention_mask = dn_meta["self_attn_mask"]
        return DETRQueryBatch(
            queries=queries,
            padding_mask=padding_mask,
            reference_points=references,
            self_attention_mask=self_attention_mask,
            num_matching_queries=matching_count,
            num_denoising_queries=dn_size,
            dn_meta=dn_meta,
        )

    def _matching_queries(
        self,
        *,
        batch_size: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        work_dtype = self.matching_query_table.dtype
        references = self.matching_reference_logits.float().sigmoid()
        encoded = _fourier_encode_values(
            references,
            num_frequencies=self.detection_point_num_frequencies,
        ).to(dtype=work_dtype)
        position = self.matching_point_projection(encoded)
        queries = self.matching_query_table + position
        return (
            queries.to(dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1),
            references.unsqueeze(0).expand(batch_size, -1, -1),
        )

    def _build_denoising_queries(
        self,
        *,
        batch_size: int,
        targets: Sequence[Mapping[str, torch.Tensor]],
        camera_intrinsics: torch.Tensor,
        image_size: torch.Tensor,
        sample_valid_mask: torch.Tensor | None,
        dtype: torch.dtype,
        num_matching_queries: int | None = None,
    ) -> dict[str, Any]:
        device = self.matching_query_table.device
        matching_count = self.num_detection_queries if num_matching_queries is None else num_matching_queries
        sample_valid = _dn_sample_valid_mask(
            targets,
            batch_size=batch_size,
            device=device,
            sample_valid_mask=sample_valid_mask,
        )
        image_size_t = normalize_image_size(
            image_size,
            batch_size=batch_size,
            device=device,
            dtype=torch.float32,
        )
        source_target_lengths: list[int] = []
        normalized_boxes_by_target: list[torch.Tensor] = []
        eligible_target_indices: list[torch.Tensor] = []
        for batch_index, target in enumerate(targets):
            source_length = _target_len_for_denoising(target)
            source_target_lengths.append(source_length)
            if not bool(sample_valid[batch_index].item()):
                boxes = torch.empty((0, 4), device=device, dtype=torch.float32)
                eligible = torch.empty(0, device=device, dtype=torch.long)
            else:
                boxes = self.box_coder.normalize_target_box2d(
                    target,
                    image_size_t[batch_index],
                ).to(device=device, dtype=torch.float32)
                if int(boxes.shape[0]) != source_length:
                    raise ValueError(
                        "target box count does not match denoising target length"
                    )
                finite_nonempty = torch.isfinite(boxes).all(dim=-1)
                finite_nonempty &= boxes[:, 2].gt(0.0) & boxes[:, 3].gt(0.0)
                for name in ('gt_2d_valid_mask', 'gt_classification_valid_mask'):
                    if name in target:
                        finite_nonempty &= torch.as_tensor(target[name], device=device, dtype=torch.bool)
                eligible = finite_nonempty.nonzero(as_tuple=False).flatten()
            normalized_boxes_by_target.append(boxes)
            eligible_target_indices.append(eligible)
        eligible_target_lengths = [
            int(indices.numel()) for indices in eligible_target_indices
        ]
        raw_max_gt = max(eligible_target_lengths, default=0)
        num_negative = _num_dn_negative_slots(self.dn_negative_ratio)
        full_negative_slots = int(math.floor(self.dn_negative_ratio))
        fractional_negative_probability = (
            self.dn_negative_ratio - float(full_negative_slots)
        )
        queries_per_gt = 1 + num_negative
        max_gt, num_groups = self._resolve_denoising_budget(
            raw_max_gt=raw_max_gt,
            queries_per_gt=queries_per_gt,
        )

        # Keep one all-padding DN token when a local rank has no usable GT (or
        # its configured budget cannot fit one full positive/negative unit).
        # Its query still traverses DN-only modules, so DDP sees those parameters
        # in the graph even though every DN objective is exactly zero.
        is_dummy = max_gt <= 0 or num_groups <= 0
        if is_dummy:
            max_gt = 0
            num_groups = 1
            group_size = 1
            dn_size = 1
            target_lengths = [0 for _ in targets]
        else:
            target_lengths = [
                min(length, max_gt) for length in eligible_target_lengths
            ]
            group_size = max_gt * queries_per_gt
            dn_size = num_groups * group_size

        camera_t = torch.as_tensor(
            camera_intrinsics,
            device=device,
            dtype=torch.float32,
        )
        if camera_t.ndim == 2:
            camera_t = camera_t.unsqueeze(0).expand(batch_size, -1, -1)
        if tuple(camera_t.shape) != (batch_size, 3, 3):
            raise ValueError(
                "camera_intrinsics must have shape [B,3,3], got "
                f"{tuple(camera_t.shape)}"
            )

        dn_reference_points = torch.zeros(
            (batch_size, dn_size, 2), device=device, dtype=torch.float32
        )
        target_boxes = torch.zeros(
            (batch_size, dn_size, 4), device=device, dtype=torch.float32
        )
        target_reg3d = torch.zeros(
            (batch_size, dn_size, 12), device=device, dtype=torch.float32
        )
        target_reg3d_reference_points = torch.zeros(
            (batch_size, dn_size, 2), device=device, dtype=torch.float32
        )
        target_projected_centers = torch.zeros(
            (batch_size, dn_size, 2), device=device, dtype=torch.float32
        )
        target_3d_valid_mask = torch.zeros(
            (batch_size, dn_size), device=device, dtype=torch.bool
        )
        target_labels = torch.zeros(
            (batch_size, dn_size), device=device, dtype=torch.float32
        )
        valid_mask = torch.zeros(
            (batch_size, dn_size), device=device, dtype=torch.bool
        )
        positive_mask = torch.zeros_like(valid_mask)
        target_indices_by_query = torch.full(
            (batch_size, dn_size), -1, device=device, dtype=torch.long
        )

        if not is_dummy:
            for batch_index, (target, num_gt) in enumerate(
                zip(targets, target_lengths)
            ):
                if num_gt <= 0:
                    continue
                raw_num_gt = int(source_target_lengths[batch_index])
                all_gt_boxes = normalized_boxes_by_target[batch_index]
                eligible_indices = eligible_target_indices[batch_index]
                if int(eligible_indices.numel()) > num_gt:
                    chosen = torch.randperm(
                        int(eligible_indices.numel()),
                        device=device,
                    )[:num_gt]
                    target_indices = eligible_indices.index_select(0, chosen)
                else:
                    target_indices = eligible_indices[:num_gt]
                gt_boxes = all_gt_boxes.index_select(0, target_indices)
                gt_3d_valid = _target_3d_valid_mask_for_denoising(
                    target,
                    raw_num_gt,
                    device=device,
                ).index_select(0, target_indices)
                gt_projected_centers = target_projected_centers_norm(
                    target,
                    camera_t[batch_index],
                    image_size_t[batch_index],
                    target_indices,
                    device=device,
                    dtype=torch.float32,
                )
                centers_finite = torch.isfinite(gt_projected_centers).all(dim=-1)
                gt_3d_valid = gt_3d_valid & centers_finite
                gt_projected_centers = torch.nan_to_num(
                    gt_projected_centers,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                forbidden_boxes = _normalized_forbidden_boxes(
                    target,
                    all_gt_boxes=all_gt_boxes,
                    image_size=image_size_t[batch_index],
                    device=device,
                )

                # Preserve [group, positive/negative slot, GT] layout while
                # encoding all groups together. Random draw order changes,
                # but the independent noise distributions are unchanged.
                repeated_boxes = gt_boxes.repeat(num_groups, 1)
                repeated_indices = target_indices.repeat(num_groups)
                positive_slots = (
                    torch.arange(num_groups, device=device)[:, None] * group_size
                    + torch.arange(num_gt, device=device)[None, :]
                ).flatten()
                points = _jitter_denoising_points(
                    repeated_boxes,
                    noise_scale=self.dn_box_noise_scale,
                    negative=False,
                )
                reg3d = self.box_coder.target_reg3d(
                    target,
                    camera_t[batch_index],
                    reference_points=points,
                    image_size=image_size_t[batch_index],
                    indices=repeated_indices,
                ).to(device=device, dtype=torch.float32)
                reg_valid = gt_3d_valid.repeat(num_groups) & torch.isfinite(reg3d).all(
                    -1
                )
                dn_reference_points[batch_index, positive_slots] = points
                target_boxes[batch_index, positive_slots] = repeated_boxes
                target_reg3d[batch_index, positive_slots] = torch.nan_to_num(
                    reg3d, nan=0.0, posinf=0.0, neginf=0.0
                )
                target_reg3d_reference_points[batch_index, positive_slots] = points
                target_projected_centers[batch_index, positive_slots] = (
                    gt_projected_centers.repeat(num_groups, 1)
                )
                target_3d_valid_mask[batch_index, positive_slots] = reg_valid
                target_labels[batch_index, positive_slots] = 1.0
                valid_mask[batch_index, positive_slots] = True
                positive_mask[batch_index, positive_slots] = True
                target_indices_by_query[batch_index, positive_slots] = repeated_indices
                for negative_index in range(num_negative):
                    if negative_index < full_negative_slots:
                        keep = torch.ones(
                            len(repeated_indices), device=device, dtype=torch.bool
                        )
                    elif fractional_negative_probability > 0.0:
                        keep = (
                            torch.rand(len(repeated_indices), device=device)
                            < fractional_negative_probability
                        )
                    else:
                        continue
                    negative_points, outside = _jitter_negative_points_avoiding_boxes(
                        repeated_boxes,
                        forbidden_boxes=forbidden_boxes,
                        noise_scale=self.dn_negative_box_noise_scale,
                    )
                    keep &= outside
                    slots = positive_slots + max_gt * (1 + negative_index)
                    dn_reference_points[batch_index, slots] = negative_points
                    valid_mask[batch_index, slots] = keep
                    target_indices_by_query[batch_index, slots] = torch.where(
                        keep, repeated_indices, torch.full_like(repeated_indices, -1)
                    )

        work_dtype = self.dn_content_embedding.dtype
        encoded = _fourier_encode_values(
            dn_reference_points,
            num_frequencies=self.detection_point_num_frequencies,
        ).to(dtype=work_dtype)
        dn_query_position = self.dn_point_projection(encoded)
        dn_queries = self.dn_content_embedding.view(1, 1, -1) + dn_query_position
        dn_queries = dn_queries.expand(batch_size, dn_size, -1)
        dn_queries = dn_queries.masked_fill(~valid_mask.unsqueeze(-1), 0.0)
        dn_query_position = dn_query_position.masked_fill(
            ~valid_mask.unsqueeze(-1), 0.0
        )
        dn_queries = dn_queries.to(dtype=dtype)
        dn_query_position = dn_query_position.to(dtype=dtype)

        self_attention_mask = _build_denoising_self_attention_mask(
            dn_size=dn_size,
            group_size=group_size,
            num_groups=num_groups,
            num_matching_queries=matching_count,
            device=device,
        )
        query_key_padding_mask = torch.cat(
            (
                ~valid_mask,
                torch.zeros(
                    (batch_size, matching_count),
                    device=device,
                    dtype=torch.bool,
                ),
            ),
            dim=1,
        )
        return {
            "queries": dn_queries,
            "query_pos": dn_query_position,
            "num_denoising_queries": dn_size,
            "num_groups": num_groups,
            "configured_num_groups": self.dn_groups,
            "group_size": group_size,
            "max_gt": max_gt,
            "raw_max_gt": raw_max_gt,
            "dn_max_queries": self.dn_max_queries,
            "queries_per_gt": queries_per_gt,
            "num_negative_queries_per_positive": num_negative,
            "negative_ratio": self.dn_negative_ratio,
            "is_dummy": is_dummy,
            "valid_mask": valid_mask,
            "positive_mask": positive_mask,
            "target_labels": target_labels,
            "target_boxes": target_boxes,
            "target_reg3d": target_reg3d,
            "target_reg3d_reference_points": target_reg3d_reference_points,
            "target_projected_centers": target_projected_centers,
            "target_3d_valid_mask": target_3d_valid_mask,
            "target_indices": target_indices_by_query,
            "camera_intrinsics": camera_t.detach(),
            "image_size": image_size_t,
            "reference_points": dn_reference_points,
            "self_attn_mask": self_attention_mask,
            "query_key_padding_mask": query_key_padding_mask,
        }

    def _resolve_denoising_budget(
        self,
        *,
        raw_max_gt: int,
        queries_per_gt: int,
    ) -> tuple[int, int]:
        max_gt = int(raw_max_gt)
        num_groups = self.dn_groups
        if max_gt <= 0:
            return 0, 0
        if self.dn_max_queries > 0:
            group_size = max_gt * int(queries_per_gt)
            max_groups_by_budget = self.dn_max_queries // max(group_size, 1)
            if max_groups_by_budget <= 0:
                max_gt = self.dn_max_queries // max(int(queries_per_gt), 1)
                if max_gt <= 0:
                    return 0, 0
                group_size = max_gt * int(queries_per_gt)
                max_groups_by_budget = max(
                    self.dn_max_queries // max(group_size, 1),
                    1,
                )
            num_groups = min(self.dn_groups, max_groups_by_budget)
        return max_gt, num_groups


def _normalized_forbidden_boxes(
    target: Mapping[str, torch.Tensor],
    *,
    all_gt_boxes: torch.Tensor,
    image_size: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    boxes = [box_cxcywh_to_xyxy(all_gt_boxes.float()).clamp(0.0, 1.0)]
    ignore_raw = target.get("ignore_boxes2d_xyxy")
    if ignore_raw is not None:
        ignore = torch.as_tensor(ignore_raw, device=device, dtype=torch.float32)
        if ignore.numel():
            if ignore.ndim != 2 or int(ignore.shape[-1]) != 4:
                raise ValueError("ignore_boxes2d_xyxy must have shape [N,4]")
            boxes.append(
                normalize_xyxy_boxes(ignore, image_size.float()).clamp(0.0, 1.0)
            )
    output = torch.cat(boxes, dim=0)
    valid = torch.isfinite(output).all(dim=-1)
    valid &= output[:, 2] > output[:, 0]
    valid &= output[:, 3] > output[:, 1]
    return output[valid]


def _jitter_negative_points_avoiding_boxes(
    source_boxes: torch.Tensor,
    *,
    forbidden_boxes: torch.Tensor,
    noise_scale: float,
    max_attempts: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    points = _jitter_denoising_points(
        source_boxes,
        noise_scale=float(noise_scale),
        negative=True,
    )
    if points.numel() == 0 or forbidden_boxes.numel() == 0:
        return points, torch.ones(
            points.shape[:-1], device=points.device, dtype=torch.bool
        )
    inside = _points_inside_any_box(points, forbidden_boxes)
    for _ in range(max(int(max_attempts) - 1, 0)):
        if not bool(inside.any().item()):
            break
        replacement = _jitter_denoising_points(
            source_boxes,
            noise_scale=float(noise_scale),
            negative=True,
        )
        points = torch.where(inside[:, None], replacement, points)
        inside = _points_inside_any_box(points, forbidden_boxes)
    return points, ~inside


def _points_inside_any_box(
    points: torch.Tensor,
    boxes_xyxy: torch.Tensor,
) -> torch.Tensor:
    x = points[:, None, 0]
    y = points[:, None, 1]
    inside = (
        (x >= boxes_xyxy[None, :, 0])
        & (x <= boxes_xyxy[None, :, 2])
        & (y >= boxes_xyxy[None, :, 1])
        & (y <= boxes_xyxy[None, :, 3])
    )
    return inside.any(dim=1)


__all__ = ["DETRQueryBatch", "DETRQueryBuilder"]
