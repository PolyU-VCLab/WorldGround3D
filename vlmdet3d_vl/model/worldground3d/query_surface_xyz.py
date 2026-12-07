"""Surface16 auxiliary head (virtual_xyz offset, metric Smooth L1 decode).

Supervised during training; ``decode`` reads the same head out at inference.
"""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .xyz_reductions import _global_sum, global_instance_mean


POINTS_PER_OBJECT = 16


class QuerySurfaceXYZ(nn.Module):
    """Predict 16 virtual-space surface offsets from object queries and normalized pixels,
    then decode to metric XYZ with GT camera intrinsics for Smooth L1 supervision.
    """

    def __init__(self, width: int, *, beta: float = 0.1) -> None:
        super().__init__()
        self.points = POINTS_PER_OBJECT
        self.beta = float(beta)
        self.query = nn.LayerNorm(width)
        self.ray = nn.Sequential(nn.Linear(26, 32), nn.GELU(), nn.Linear(32, 32))
        self.head = nn.Sequential(
            nn.Linear(width + 32, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 3),
        )
        nn.init.normal_(self.head[-1].weight, std=0.001)
        nn.init.constant_(self.head[-1].bias, 0.0)
        self.register_buffer(
            "frequencies", 2.0 ** torch.arange(6) * math.pi, persistent=False
        )

    def _offsets(self, query_states, uv):
        """Virtual-space offsets [N,P,3] for query states [N,W] at normalized pixels uv [N,P,2]."""
        dtype = self.head[0].weight.dtype
        q = self.query(query_states.to(dtype))[:, None].expand(-1, uv.shape[1], -1)
        phase = uv[..., None] * self.frequencies.to(uv)
        encoded = torch.cat((uv, phase.sin().flatten(-2), phase.cos().flatten(-2)), -1)
        return self.head(torch.cat((q, self.ray(encoded.to(dtype))), -1)).float()

    @torch.no_grad()
    def decode(self, query_states, pixel_xy, image_size_wh, centers, virtual_scale):
        """Metric camera-frame surface points [N,P,3] seen at canvas pixels ``pixel_xy`` [N,P,2].

        ``centers`` [N,3] are the decoded metric box centers and ``virtual_scale`` [N] is
        ``virtual_focal / sqrt(fx * fy)`` of the intrinsics used for metric decoding.
        """
        size = torch.as_tensor(image_size_wh, device=pixel_xy.device, dtype=torch.float32)
        offset = self._offsets(query_states, pixel_xy.float() / size)
        return centers.float()[:, None, :] + offset / virtual_scale.float()[:, None, None]

    def forward(
        self,
        states,
        match_bundle,
        targets,
        *,
        num_denoising_queries: int,
        predicted_centers,
        virtual_scale,
    ):
        if states.ndim != 4 or states.shape[1] != 1:
            raise ValueError("QuerySurfaceXYZ requires one query group")
        if virtual_scale is None or virtual_scale.shape != (states.shape[0],):
            raise ValueError("virtual_scale must contain one GT-K scale per image")
        virtual_scale = virtual_scale.detach().to(
            device=states.device, dtype=torch.float32
        )
        if not torch.isfinite(virtual_scale).all() or not (virtual_scale > 0).all():
            raise ValueError("Invalid virtual surface scale")

        ids = match_bundle.matched_target_indices[:, 0].detach()
        positive = match_bundle.positive_mask[:, 0].detach().bool()
        qstates = states[
            :, 0, num_denoising_queries : num_denoising_queries + ids.shape[1]
        ]
        if predicted_centers.shape != (*ids.shape, 3):
            raise ValueError(
                "Surface centers must align with matching queries [B,Q,3]"
            )

        # Keep every auxiliary parameter in the autograd graph for DDP on empty ranks.
        zero = states.reshape(-1)[:0].sum() + predicted_centers.reshape(-1)[:0].sum()
        zero = zero + sum(p.reshape(-1)[:1].sum() * 0 for p in self.parameters())
        total = zero.float()
        objects = zero.detach().float()
        stats = torch.zeros(11, device=states.device, dtype=torch.float32)

        for b, target in enumerate(targets):
            labels = target.get("surface_xyz_points")
            if labels is None:
                raise RuntimeError(
                    "QuerySurfaceXYZ requires surface_xyz_points for every training row"
                )
            query_idx = positive[b].nonzero(as_tuple=False).flatten()
            gt_idx = ids[b, query_idx]
            if not len(query_idx):
                continue
            if (gt_idx < 0).any():
                raise ValueError("Positive match has no GT index")

            labels = {
                k: v.to(device=states.device).detach().index_select(0, gt_idx)
                for k, v in labels.items()
            }
            mask = labels["valid"].bool()
            mask &= target["gt_3d_valid_mask"].to(states.device).bool()[gt_idx, None]
            if mask.shape != (len(query_idx), self.points):
                raise ValueError("QuerySurfaceXYZ point budget mismatch")

            support = mask.any(-1)
            stats[0] += len(query_idx)
            if not support.any():
                continue

            query_idx = query_idx[support]
            labels = {k: v[support] for k, v in labels.items()}
            mask = mask[support]

            size = torch.as_tensor(
                target["image_size"], device=states.device, dtype=torch.float32
            )
            uv = labels["pixel_xy"].float() / size
            offset = self._offsets(qstates[b, query_idx], uv)

            # Head predicts a direct virtual-space offset; center gradients stay attached.
            scale = virtual_scale[b]
            prediction = predicted_centers[b, query_idx].float()[:, None, :] * scale + offset
            surface = labels["surface_xyz_m"].float() * scale
            weight = labels["weights"].float()
            if not (
                torch.isfinite(prediction[mask]).all()
                and torch.isfinite(surface[mask]).all()
                and torch.isfinite(weight[mask]).all()
                and (weight[mask] == 1).all()
            ):
                raise FloatingPointError(
                    "Invalid surface prediction/label or non-unit point weight"
                )

            # Decode virtual prediction/target back to metric meters for Smooth L1 loss.
            loss = F.smooth_l1_loss(
                prediction / scale,
                surface / scale,
                beta=self.beta,
                reduction="none",
            ).mean(-1)
            per_object = (
                torch.where(mask, loss * weight, torch.zeros_like(loss))
            ).sum(-1) / mask.sum(-1).clamp_min(1)
            total = total + per_object.sum()
            objects = objects + support.sum()

            error = (prediction - surface).abs()
            stats[5:8] += torch.where(mask[..., None], error / scale, 0).sum((0, 1))
            stats[8:11] += torch.where(mask[..., None], error, 0).sum((0, 1))
            stats[1] += mask.sum()
            stats[2] += (mask & labels["is_original"].bool()).sum()
            stats[3] += support.sum()
            stats[4] += (mask.sum(-1) == self.points).sum()

        loss, _, count = global_instance_mean(total, objects)
        stats = _global_sum(stats)
        diagnostics = dict(
            metric_query_surface_xyz_matched_objects=stats[0],
            metric_query_surface_xyz_supervised_objects=count,
            metric_query_surface_xyz_points=stats[1],
            metric_query_surface_xyz_points_per_object=stats[1] / count.clamp_min(1),
            metric_query_surface_xyz_original_fraction=stats[2] / stats[1].clamp_min(1),
            metric_query_surface_xyz_object_coverage=count / stats[0].clamp_min(1),
            metric_query_surface_xyz_full16_fraction=stats[4] / count.clamp_min(1),
        )
        for axis, i in zip("xyz", range(5, 8)):
            diagnostics[f"metric_query_surface_xyz_mae_{axis}_m"] = stats[
                i
            ] / stats[1].clamp_min(1)
        for axis, i in zip("xyz", range(8, 11)):
            diagnostics[f"metric_query_surface_xyz_mae_{axis}_virtual"] = stats[
                i
            ] / stats[1].clamp_min(1)
        return loss, diagnostics
