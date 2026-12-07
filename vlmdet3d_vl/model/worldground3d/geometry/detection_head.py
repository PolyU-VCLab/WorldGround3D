# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn


class _ProgressiveMLP(nn.Module):
    """Width-reducing MLP with checkpoint-compatible ``net`` parameter names."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        output_dim: int,
    ) -> None:
        super().__init__()
        dims = [int(input_dim), *(int(dim) for dim in hidden_dims), int(output_dim)]
        layers: list[nn.Module] = []
        for layer_idx, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            layers.append(nn.Linear(in_dim, out_dim))
            if layer_idx != len(dims) - 2:
                layers.append(nn.GELU())
        self.net = nn.Sequential(*layers)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.forward_output(self.forward_features(value))

    def forward_features(self, value: torch.Tensor) -> torch.Tensor:
        """Return the branch-local feature immediately before its output layer."""

        for layer in tuple(self.net.children())[:-1]:
            value = layer(value)
        return value

    def forward_output(self, value: torch.Tensor) -> torch.Tensor:
        return self.net[-1](value)


class TextConditioned3DHead(nn.Module):
    """One shared progressive head for optional targetness and box regression.

    The matching queries use learned 2D point references. Predicted centers
    are inverse-sigmoid residuals from those points, while width and height are
    absolute sigmoid predictions.  The direct 3D regressor uses the same point
    as its projected-center origin.  DN queries share this exact head.
    """

    def __init__(
        self,
        d_model: int,
        reg_dim: int = 12,
        *,
        init_std: float = 0.02,
        head_init_std: float = 0.001,
        targetness_prior_prob: float = 0.01,
        init_depth: float = 10.0,
        init_dims: Sequence[float] = (1.0, 1.0, 1.0),
        depth_scale: float = 2.0,
        dim_scale: float = 2.0,
        predict_targetness: bool = True,
    ) -> None:
        super().__init__()
        half_dim = max(1, int(d_model) // 2)
        quarter_dim = max(1, int(d_model) // 4)
        self.predict_targetness = bool(predict_targetness)
        if self.predict_targetness:
            self.targetness_head = _ProgressiveMLP(d_model, (half_dim,), 1)
        self.box2d_head = _ProgressiveMLP(
            d_model,
            (half_dim, quarter_dim),
            4,
        )
        self.reg3d_head = _ProgressiveMLP(
            d_model,
            (half_dim, quarter_dim),
            int(reg_dim),
        )
        self.reg3d_feature_width = quarter_dim
        self.init_std = float(init_std)
        self.head_init_std = float(head_init_std)
        self.targetness_prior_prob = float(targetness_prior_prob)
        self.init_depth = float(init_depth)
        self.init_dims = tuple(float(value) for value in init_dims)
        self.depth_scale = float(depth_scale)
        self.dim_scale = float(dim_scale)
        if len(self.init_dims) != 3:
            raise ValueError("init_dims must contain exactly three values")
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _init_mlp(self.box2d_head, self.init_std)
        _init_mlp(self.reg3d_head, self.init_std)
        if self.predict_targetness:
            _init_mlp(self.targetness_head, self.init_std)
            targetness_out = _linear_layers(self.targetness_head)[-1]
            with torch.no_grad():
                if self.init_std > 0.0:
                    targetness_out.weight.mul_(self.head_init_std / self.init_std)
                else:
                    targetness_out.weight.zero_()
            nn.init.constant_(
                targetness_out.bias,
                _logit_scalar(self.targetness_prior_prob),
            )

        box_out = _linear_layers(self.box2d_head)[-1]
        with torch.no_grad():
            box_out.weight.zero_()
            box_out.bias.zero_()
            # Point-reference mode predicts width/height as absolute logits.
            box_out.bias[2:].fill_(-2.0)

        reg_out = _linear_layers(self.reg3d_head)[-1]
        nn.init.normal_(reg_out.weight, mean=0.0, std=self.head_init_std)
        reg_bias = torch.zeros_like(reg_out.bias)
        reg_bias[2] = math.log(max(self.init_depth, 1e-6)) * self.depth_scale
        dims = torch.tensor(
            self.init_dims,
            dtype=reg_bias.dtype,
            device=reg_bias.device,
        ).clamp_min(1e-6)
        reg_bias[3:6] = torch.log(dims) * self.dim_scale
        # Continuous 6D rotation stores the first two rows of the matrix.
        # Initialize every query to the identity rotation instead of the
        # degenerate all-zero 6D code.
        reg_bias[6:12] = reg_bias.new_tensor((1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
        with torch.no_grad():
            reg_out.bias.copy_(reg_bias)

    def forward(
        self,
        queries: torch.Tensor,
        reference_points: torch.Tensor | None = None,
        reg3d_reference_points: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if reference_points is None:
            raise ValueError("TextConditioned3DHead requires point references")
        if reference_points.ndim < 1 or int(reference_points.shape[-1]) != 2:
            raise ValueError(
                "reference_points must have last dimension 2, got "
                f"{tuple(reference_points.shape)}"
            )

        box_logits = self.box2d_head(queries)
        reference_points = reference_points.to(
            device=queries.device,
            dtype=torch.float32,
        )
        while reference_points.ndim < box_logits.ndim:
            reference_points = reference_points.unsqueeze(0)
        try:
            reference_points = reference_points.expand(
                *box_logits.shape[:-1],
                2,
            )
        except RuntimeError as error:
            raise ValueError(
                "reference_points are not broadcastable to queries: "
                f"references={tuple(reference_points.shape)}, "
                f"queries={tuple(queries.shape)}"
            ) from error

        if reg3d_reference_points is None:
            reg3d_reference_points = reference_points
        else:
            reg3d_reference_points = reg3d_reference_points.to(
                device=queries.device,
                dtype=torch.float32,
            )
            if (
                reg3d_reference_points.ndim < 1
                or int(reg3d_reference_points.shape[-1]) != 2
            ):
                raise ValueError(
                    "reg3d_reference_points must have last dimension 2, got "
                    f"{tuple(reg3d_reference_points.shape)}"
                )
            while reg3d_reference_points.ndim < box_logits.ndim:
                reg3d_reference_points = reg3d_reference_points.unsqueeze(0)
            try:
                reg3d_reference_points = reg3d_reference_points.expand(
                    *box_logits.shape[:-1],
                    2,
                )
            except RuntimeError as error:
                raise ValueError(
                    "reg3d_reference_points are not broadcastable to queries: "
                    f"references={tuple(reg3d_reference_points.shape)}, "
                    f"queries={tuple(queries.shape)}"
                ) from error

        pred_center = (
            box_logits[..., :2].float() + _inverse_sigmoid(reference_points)
        ).sigmoid()
        pred_size = box_logits[..., 2:4].float().sigmoid()
        output = {
            "pred_box2d": torch.cat((pred_center, pred_size), dim=-1),
            "pred_reg3d": self.reg3d_head(queries),
            "pred_reference_points": reference_points,
            "pred_reg3d_reference_points": reg3d_reference_points,
        }
        if self.predict_targetness:
            output["pred_target_logits"] = self.targetness_head(queries).squeeze(-1)
        return output

    def reg3d_features(
        self,
        queries: torch.Tensor,
        *,
        detach_queries: bool = False,
    ) -> torch.Tensor:
        """Expose branch-local geometry features for train-only supervision.

        ``detach_queries`` confines an auxiliary gradient to the 3D regression
        branch and its probe, avoiding direct pressure on the shared decoder.
        """

        if detach_queries:
            queries = queries.detach()
        return self.reg3d_head.forward_features(queries)


def _linear_layers(module: nn.Module) -> list[nn.Linear]:
    return [item for item in module.modules() if isinstance(item, nn.Linear)]


def _init_mlp(module: nn.Module, std: float) -> None:
    for layer in _linear_layers(module):
        nn.init.normal_(layer.weight, mean=0.0, std=std)
        nn.init.zeros_(layer.bias)


def _logit_scalar(probability: float) -> float:
    probability = min(max(float(probability), 1e-6), 1.0 - 1e-6)
    return math.log(probability / (1.0 - probability))


def _inverse_sigmoid(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp(1e-6, 1.0 - 1e-6)
    return torch.log(value / (1.0 - value))
