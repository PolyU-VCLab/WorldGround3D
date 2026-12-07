# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Single-memory DETR over concatenated multi-layer Qwen hidden states."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .geometry.detection_head import TextConditioned3DHead


_SDPA_BACKENDS = frozenset({"sdpa", "sdpa_math", "sdpa_efficient"})
_CROSS_ATTENTION_BACKENDS = _SDPA_BACKENDS | {"flash_attn_varlen"}


def _validate_sdpa_backend(
    value: str,
    *,
    owner: str,
    allow_flash_varlen: bool = False,
) -> str:
    backend = str(value)
    allowed = _CROSS_ATTENTION_BACKENDS if allow_flash_varlen else _SDPA_BACKENDS
    if backend not in allowed:
        choices = "'sdpa', 'sdpa_math', or 'sdpa_efficient'"
        if allow_flash_varlen:
            choices += ", or 'flash_attn_varlen'"
        raise ValueError(
            f"{owner} must be {choices}"
        )
    return backend


def _sdpa_backend_context(backend: str):
    forced_backend = {
        "sdpa_math": SDPBackend.MATH,
        "sdpa_efficient": SDPBackend.EFFICIENT_ATTENTION,
    }.get(backend)
    return (
        sdpa_kernel(forced_backend)
        if forced_backend is not None
        else nullcontext()
    )


def _fp32_self_attention(
    attention: nn.MultiheadAttention,
    hidden: torch.Tensor,
    *,
    key_padding_mask: torch.Tensor,
    attn_mask: torch.Tensor | None,
) -> torch.Tensor:
    """FP32 projections and SDPA, retaining checkpoint/optimizer parameter dtypes.

    Casts remain differentiable; output returns to the surrounding decoder dtype.
    Disabling autocast is necessary even with explicitly FP32 inputs/weights.
    """
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        query = hidden.float().transpose(0, 1)
        output, _ = F.multi_head_attention_forward(
            query, query, query,
            embed_dim_to_check=attention.embed_dim,
            num_heads=attention.num_heads,
            in_proj_weight=attention.in_proj_weight.float(),
            in_proj_bias=None if attention.in_proj_bias is None else attention.in_proj_bias.float(),
            bias_k=None, bias_v=None, add_zero_attn=False,
            dropout_p=attention.dropout,
            out_proj_weight=attention.out_proj.weight.float(),
            out_proj_bias=None if attention.out_proj.bias is None else attention.out_proj.bias.float(),
            training=attention.training,
            key_padding_mask=key_padding_mask,
            need_weights=False,
            attn_mask=attn_mask,
        )
    return output.transpose(0, 1).to(dtype=hidden.dtype)


def _flash_attn_varlen_cross_attention(
    attention: nn.MultiheadAttention,
    query: torch.Tensor,
    key_memory: torch.Tensor,
    value_memory: torch.Tensor,
    *,
    query_padding_mask: torch.Tensor,
    memory_padding_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply MHA projections around padding-free FlashAttention-2."""

    try:
        from flash_attn.bert_padding import pad_input, unpad_input
        from flash_attn.flash_attn_interface import flash_attn_varlen_func
    except ImportError as error:
        raise RuntimeError(
            "flash_attn_varlen cross-attention requires flash-attn"
        ) from error

    batch_size, query_length, width = map(int, query.shape)
    memory_batch, memory_length, memory_width = map(int, key_memory.shape)
    if memory_batch != batch_size or memory_width != width:
        raise ValueError("cross-attention query and memory dimensions must align")
    if tuple(value_memory.shape) != tuple(key_memory.shape):
        raise ValueError("cross-attention key and value memory must align")
    num_heads = int(attention.num_heads)
    head_dim = width // num_heads
    weight = attention.in_proj_weight
    bias = attention.in_proj_bias
    query_bias = None if bias is None else bias[:width]
    key_bias = None if bias is None else bias[width : 2 * width]
    value_bias = None if bias is None else bias[2 * width :]
    projected_query = F.linear(query, weight[:width], query_bias).view(
        batch_size, query_length, num_heads, head_dim
    )
    projected_key = F.linear(
        key_memory, weight[width : 2 * width], key_bias
    ).view(batch_size, memory_length, num_heads, head_dim)
    projected_value = F.linear(
        value_memory, weight[2 * width :], value_bias
    ).view(batch_size, memory_length, num_heads, head_dim)

    query_unpadded, query_indices, cu_query, max_query, _ = unpad_input(
        projected_query,
        ~query_padding_mask,
    )
    key_unpadded, _, cu_memory, max_memory, _ = unpad_input(
        projected_key,
        ~memory_padding_mask,
    )
    value_unpadded, _, _, _, _ = unpad_input(
        projected_value,
        ~memory_padding_mask,
    )
    output_unpadded = flash_attn_varlen_func(
        query_unpadded,
        key_unpadded,
        value_unpadded,
        cu_query,
        cu_memory,
        max_query,
        max_memory,
        dropout_p=float(attention.dropout) if attention.training else 0.0,
        causal=False,
    )
    output = pad_input(
        output_unpadded,
        query_indices,
        batch_size,
        query_length,
    ).reshape(batch_size, query_length, width)
    return F.linear(output, attention.out_proj.weight, attention.out_proj.bias)


class WorldGround3DHiddenFusion(nn.Module):
    """Concatenate selected Qwen states, then apply one Linear and RMSNorm."""

    def __init__(
        self,
        text_width: int,
        num_selected_layers: int,
        bridge_width: int,
    ) -> None:
        super().__init__()
        if min(text_width, num_selected_layers, bridge_width) <= 0:
            raise ValueError("hidden-state fusion dimensions must be positive")
        self.text_width = int(text_width)
        self.num_selected_layers = int(num_selected_layers)
        self.bridge_width = int(bridge_width)
        self.projection = nn.Linear(
            self.text_width * self.num_selected_layers,
            self.bridge_width,
            bias=False,
        )
        self.norm = nn.RMSNorm(self.bridge_width)

    def forward(
        self,
        selected_hidden_states: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        if len(selected_hidden_states) != self.num_selected_layers:
            raise ValueError(
                "selected Qwen layer count mismatch: "
                f"expected {self.num_selected_layers}, "
                f"got {len(selected_hidden_states)}"
            )
        first_shape = tuple(selected_hidden_states[0].shape)
        if len(first_shape) != 3 or first_shape[-1] != self.text_width:
            raise ValueError(
                "Qwen hidden states must be [B,S,text_width], got "
                f"{first_shape}"
            )
        for hidden in selected_hidden_states[1:]:
            if tuple(hidden.shape) != first_shape:
                raise ValueError(
                    "all selected Qwen hidden states must have identical shape"
                )
        projection_weight = self.projection.weight
        concatenated = torch.cat(tuple(selected_hidden_states), dim=-1).to(
            device=projection_weight.device,
            dtype=projection_weight.dtype,
        )
        return self.norm(self.projection(concatenated))


@dataclass(frozen=True)
class DirectDetectorOutput:
    """Decoder states produced by the plain single-memory DETR."""

    object_states: torch.Tensor
    fused_context: torch.Tensor
    auxiliary_object_states: tuple[torch.Tensor, ...]
    object_padding_mask: torch.Tensor
    num_groups: int = 1


class Direct3DDetectionHead(TextConditioned3DHead):
    def __init__(
        self,
        width: int,
        *,
        init_depth: float,
        init_dims: Sequence[float],
        depth_scale: float,
        dim_scale: float,
        targetness_prior_prob: float,
    ) -> None:
        super().__init__(
            width,
            init_depth=init_depth,
            init_dims=init_dims,
            depth_scale=depth_scale,
            dim_scale=dim_scale,
            targetness_prior_prob=targetness_prior_prob,
            predict_targetness=True,
        )


class DirectSwiGLUFFN(nn.Module):
    """Bias-free Qwen-style SwiGLU feed-forward block."""

    def __init__(self, width: int, intermediate_width: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(width, intermediate_width, bias=False)
        self.up_proj = nn.Linear(width, intermediate_width, bias=False)
        self.down_proj = nn.Linear(intermediate_width, width, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


class DirectDETRDecoderLayer(nn.Module):
    """Pre-norm DETR layer with self-attention, cross-attention, and SwiGLU."""

    def __init__(
        self,
        width: int,
        num_heads: int,
        *,
        intermediate_width: int,
        dropout: float,
        self_attention_backend: str = "sdpa",
        self_attention_fp32: bool = False,
        cross_attention_backend: str = "sdpa",
    ) -> None:
        super().__init__()
        self_attention_backend = _validate_sdpa_backend(
            self_attention_backend,
            owner="DirectDETRDecoderLayer self_attention_backend",
        )
        cross_attention_backend = _validate_sdpa_backend(
            cross_attention_backend,
            owner="DirectDETRDecoderLayer cross_attention_backend",
            allow_flash_varlen=True,
        )
        hidden_width = int(intermediate_width)
        if hidden_width < int(width):
            raise ValueError("intermediate_width must be at least the decoder width")
        self.self_attention_backend = self_attention_backend
        self.self_attention_fp32 = bool(self_attention_fp32)
        self.cross_attention_backend = cross_attention_backend
        self.self_norm = nn.RMSNorm(width)
        self.self_attention = nn.MultiheadAttention(
            width,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_norm = nn.RMSNorm(width)
        self.memory_norm = nn.RMSNorm(width)
        self.cross_attention = nn.MultiheadAttention(
            width,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.RMSNorm(width)
        self.ffn = DirectSwiGLUFFN(width, hidden_width)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        queries: torch.Tensor,
        *,
        query_padding_mask: torch.Tensor,
        self_attention_mask: torch.Tensor | None,
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor,
        memory_position_encoding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized = self.self_norm(queries)
        # DN-DETR combines a static group mask with per-sample query padding.
        # Automatic SDPA dispatch chooses a kernel that supports that exact
        # mask instead of forcing an incompatible FlashAttention path.
        with _sdpa_backend_context(self.self_attention_backend):
            if self.self_attention_fp32:
                self_output = _fp32_self_attention(
                    self.self_attention, normalized,
                    key_padding_mask=query_padding_mask,
                    attn_mask=self_attention_mask,
                )
            else:
                self_output = self.self_attention(
                    normalized,
                    normalized,
                    normalized,
                    key_padding_mask=query_padding_mask,
                    attn_mask=self_attention_mask,
                    need_weights=False,
                )[0]
        queries = queries + self.dropout(self_output)
        normalized_memory = self.memory_norm(memory)
        if memory_position_encoding is None:
            key_memory = normalized_memory
        else:
            if tuple(memory_position_encoding.shape) != tuple(memory.shape):
                raise ValueError("memory position encoding must align with memory")
            key_memory = normalized_memory + memory_position_encoding.to(
                device=normalized_memory.device,
                dtype=normalized_memory.dtype,
            )
        # Cross-attention has only sequence padding, so it can remove invalid
        # rows and run exact variable-length FlashAttention-2.
        normalized_queries = self.cross_norm(queries)
        if self.cross_attention_backend == "flash_attn_varlen":
            cross_output = _flash_attn_varlen_cross_attention(
                self.cross_attention,
                normalized_queries,
                key_memory,
                normalized_memory,
                query_padding_mask=query_padding_mask,
                memory_padding_mask=memory_padding_mask,
            )
        else:
            with _sdpa_backend_context(self.cross_attention_backend):
                cross_output = self.cross_attention(
                    normalized_queries,
                    key_memory,
                    normalized_memory,
                    key_padding_mask=memory_padding_mask,
                    need_weights=False,
                )[0]
        queries = queries + self.dropout(cross_output)
        queries = queries + self.dropout(self.ffn(self.ffn_norm(queries)))
        return queries.masked_fill(query_padding_mask[..., None], 0.0)


class WorldGround3DDetector(nn.Module):
    """A single-memory direct DETR decoder over fused Qwen context.

    Selected post-layer Qwen features are concatenated on the channel
    axis and projected once.  That normalized sequence is the complete and
    only cross-attention memory used by every decoder layer.
    """

    def __init__(
        self,
        *,
        text_width: int,
        selected_layer_ids: Sequence[int],
        width: int,
        num_layers: int,
        num_heads: int,
        intermediate_width: int,
        dropout: float,
        use_activation_checkpointing: bool,
        self_attention_backend: str = "sdpa",
        self_attention_fp32: bool = False,
        cross_attention_backend: str = "sdpa",
    ) -> None:
        super().__init__()
        if not tuple(selected_layer_ids):
            raise ValueError("at least one selected Qwen layer is required")
        if int(num_layers) <= 0:
            raise ValueError("direct DETR requires at least one decoder layer")
        if int(width) % int(num_heads):
            raise ValueError("direct DETR width must be divisible by num_heads")
        self_attention_backend = _validate_sdpa_backend(
            self_attention_backend,
            owner="WorldGround3DDetector self_attention_backend",
        )
        cross_attention_backend = _validate_sdpa_backend(
            cross_attention_backend,
            owner="WorldGround3DDetector cross_attention_backend",
            allow_flash_varlen=True,
        )
        self.width = int(width)
        self.num_layers = int(num_layers)
        self.intermediate_width = int(intermediate_width)
        if self.intermediate_width < self.width:
            raise ValueError(
                "direct DETR intermediate width must be at least its model width"
            )
        self.self_attention_backend = self_attention_backend
        self.self_attention_fp32 = bool(self_attention_fp32)
        self.cross_attention_backend = cross_attention_backend
        self.use_activation_checkpointing = bool(use_activation_checkpointing)
        self.selected_layer_ids = tuple(int(value) for value in selected_layer_ids)
        self.context_fusion = WorldGround3DHiddenFusion(
            int(text_width),
            len(self.selected_layer_ids),
            self.width,
        )
        self.layers = nn.ModuleList(
            DirectDETRDecoderLayer(
                self.width,
                int(num_heads),
                intermediate_width=self.intermediate_width,
                dropout=float(dropout),
                self_attention_backend=self.self_attention_backend,
                self_attention_fp32=self.self_attention_fp32,
                cross_attention_backend=self.cross_attention_backend,
            )
            for _ in range(self.num_layers)
        )
        self.output_norm = nn.RMSNorm(self.width)

    def forward(
        self,
        object_queries: torch.Tensor,
        object_padding_mask: torch.Tensor,
        *,
        object_self_attention_mask: torch.Tensor | None,
        selected_qwen_hidden_states: Sequence[torch.Tensor],
        qwen_context_padding_mask: torch.Tensor,
        memory_position_encoding: torch.Tensor | None = None,
    ) -> DirectDetectorOutput:
        if object_queries.ndim != 3 or int(object_queries.shape[-1]) != self.width:
            raise ValueError(
                "object_queries must have shape [B,Q,direct_detector_width]"
            )
        batch_size, num_queries = map(int, object_queries.shape[:2])
        if tuple(object_padding_mask.shape) != (batch_size, num_queries):
            raise ValueError("object_padding_mask must align with object queries")
        memory = self.context_fusion(selected_qwen_hidden_states)
        if int(memory.shape[0]) != batch_size:
            raise ValueError("Qwen and detector batch dimensions must match")
        if tuple(qwen_context_padding_mask.shape) != tuple(memory.shape[:2]):
            raise ValueError(
                "Qwen context padding mask must align with fused memory"
            )
        memory_padding_mask = qwen_context_padding_mask.to(
            device=memory.device,
            dtype=torch.bool,
        )
        if bool(memory_padding_mask.all(dim=1).any().item()):
            raise ValueError("each detector sample requires valid Qwen context")
        if memory_position_encoding is not None:
            if tuple(memory_position_encoding.shape) != tuple(memory.shape):
                raise ValueError("memory position encoding must align with memory")
            if not bool(torch.isfinite(memory_position_encoding).all().item()):
                raise FloatingPointError("memory position encoding must be finite")
            memory_position_encoding = memory_position_encoding.masked_fill(
                memory_padding_mask.unsqueeze(-1), 0.0
            )
        if os.environ.get("WORLDGROUND3D_DEBUG_ATTENTION_INPUTS", "0") == "1":
            finite = torch.isfinite(memory.detach())
            valid_elements = (~memory_padding_mask).unsqueeze(-1).expand_as(finite)
            padded_elements = memory_padding_mask.unsqueeze(-1).expand_as(finite)
            valid_nonfinite = int((~finite & valid_elements).sum().item())
            padded_nonfinite = int((~finite & padded_elements).sum().item())
            rank = (
                torch.distributed.get_rank()
                if torch.distributed.is_available()
                and torch.distributed.is_initialized()
                else 0
            )
            finite_values = memory.detach()[finite]
            max_abs = (
                float(finite_values.abs().max().item())
                if finite_values.numel()
                else float("nan")
            )
            print(
                "WORLDGROUND3D_ATTENTION_INPUT "
                f"rank={rank} shape={tuple(memory.shape)} "
                f"valid_lengths={(~memory_padding_mask).sum(dim=1).tolist()} "
                f"valid_nonfinite={valid_nonfinite} "
                f"padded_nonfinite={padded_nonfinite} max_abs={max_abs}",
                flush=True,
            )
            if valid_nonfinite or padded_nonfinite:
                raise FloatingPointError(
                    "non-finite fused memory before direct DETR attention: "
                    f"valid={valid_nonfinite}, padded={padded_nonfinite}"
                )

        queries = object_queries.to(device=memory.device, dtype=memory.dtype)
        query_padding = object_padding_mask.to(device=memory.device, dtype=torch.bool)
        self_mask = (
            None
            if object_self_attention_mask is None
            else object_self_attention_mask.to(device=memory.device, dtype=torch.bool)
        )
        states_by_layer: list[torch.Tensor] = []
        for layer in self.layers:
            if self.use_activation_checkpointing and self.training:
                def run_layer(
                    query_value: torch.Tensor,
                    context_value: torch.Tensor,
                    *,
                    current_layer: DirectDETRDecoderLayer = layer,
                ) -> torch.Tensor:
                    return current_layer(
                        query_value,
                        query_padding_mask=query_padding,
                        self_attention_mask=self_mask,
                        memory=context_value,
                        memory_padding_mask=memory_padding_mask,
                        memory_position_encoding=memory_position_encoding,
                    )

                queries = checkpoint(
                    run_layer,
                    queries,
                    memory,
                    use_reentrant=False,
                )
            else:
                queries = layer(
                    queries,
                    query_padding_mask=query_padding,
                    self_attention_mask=self_mask,
                    memory=memory,
                    memory_padding_mask=memory_padding_mask,
                    memory_position_encoding=memory_position_encoding,
                )
            # Match StreamPETR's decoder-output guard: prevent a non-finite
            # decoder value from entering the prediction heads.  This is a
            # safety belt, not a substitute for a stable attention backward;
            # distributed training still aborts on any non-finite gradient.
            states_by_layer.append(
                torch.nan_to_num(
                    self.output_norm(queries),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
            )

        final = states_by_layer[-1][:, None]
        auxiliary = tuple(value[:, None] for value in states_by_layer[:-1])
        return DirectDetectorOutput(
            object_states=final,
            fused_context=memory,
            auxiliary_object_states=auxiliary,
            object_padding_mask=query_padding,
        )


__all__ = [
    "WorldGround3DDetector",
    "WorldGround3DHiddenFusion",
    "Direct3DDetectionHead",
    "DirectDETRDecoderLayer",
    "DirectDetectorOutput",
]
