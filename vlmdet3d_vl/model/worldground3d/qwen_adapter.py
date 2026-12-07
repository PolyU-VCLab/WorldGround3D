# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Qwen3.5 multimodal backbone with selective post-layer capture."""

from __future__ import annotations

import inspect
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .config import (
    FrozenBackboneSpec,
    WorldGround3DConfig,
    build_target_layer_ids,
)


@dataclass(frozen=True)
class FrozenQwen35Output:
    """Outputs from one Qwen3.5 pass.

    Tensors are detached in the default frozen mode and retain their autograd
    graph when the adapter is explicitly constructed with ``trainable=True``.
    """

    selected_hidden_states: tuple[torch.Tensor, ...]
    attention_mask: torch.Tensor
    last_hidden_state: torch.Tensor | None
    layer_ids: tuple[int, ...]

    @property
    def hidden_states(self) -> tuple[torch.Tensor, ...]:
        """Short alias used by bridge callers."""

        return self.selected_hidden_states


class LoRALinear(nn.Module):
    """A dependency-free LoRA update around one frozen Linear layer."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(float(dropout))
        factory = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, base.in_features, **factory)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, self.rank, **factory)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.base.requires_grad_(False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        update = nn.functional.linear(self.dropout(inputs), self.lora_A)
        update = nn.functional.linear(update, self.lora_B)
        return self.base(inputs) + update * self.scaling


class FrozenQwen35Adapter(nn.Module):
    """Run Qwen3.5 once and expose configured post-layer features.

    The adapter intentionally calls the multimodal base model rather than the
    conditional-generation wrapper, avoiding an unnecessary full-vocabulary
    logits tensor.  Selected decoder layers are observed with temporary forward
    hooks; ``output_hidden_states=True`` is never used.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        processor: Any | None = None,
        selected_layer_ids: Sequence[int] | None = None,
        bridge_layers: int = 6,
        worldground3d_config: WorldGround3DConfig | None = None,
        model_id: str | None = None,
        revision: str | None = None,
        trainable: bool = False,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(model, nn.Module):
            raise TypeError("FrozenQwen35Adapter.model must be an nn.Module")
        self.model = model
        self.processor = processor
        self.model_id = model_id
        self.backbone_source = (
            str(Path(model_id).resolve()) if model_id and Path(model_id).is_dir() else model_id
        )
        self.revision = revision
        self.worldground3d_config = worldground3d_config
        self.trainable = bool(trainable)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.online_packing = bool(
            worldground3d_config.qwen_online_packing if worldground3d_config is not None else False
        )
        if self.gradient_checkpointing and not self.trainable:
            raise ValueError(
                "Qwen3.5 gradient checkpointing requires trainable=True"
            )

        hf_config = getattr(model, "config", None)
        if hf_config is None:
            raise ValueError("Qwen3.5 model is missing its HF config")
        self.spec = FrozenBackboneSpec.from_hf_config(hf_config)
        # These are views into ``self.model``.  Keep non-registering references
        # so state_dict/FSDP does not see duplicate aliases of the full frozen
        # language stack.
        language_model = _resolve_language_model(model)
        layers = _resolve_language_layers(language_model)
        object.__setattr__(self, "_language_model", language_model)
        object.__setattr__(self, "_layers", layers)
        if len(self._layers) != self.spec.text_layers:
            raise ValueError(
                "loaded Qwen3.5 layer count does not match its config: "
                f"model={len(self._layers)}, config={self.spec.text_layers}"
            )

        if selected_layer_ids is None:
            if worldground3d_config is not None:
                selected_layer_ids = worldground3d_config.resolve_teacher_layer_ids(
                    self.spec
                )
            else:
                selected_layer_ids = build_target_layer_ids(
                    self.spec.text_layers,
                    int(bridge_layers),
                )
        self.layer_ids = _validate_layer_ids(
            selected_layer_ids,
            num_layers=self.spec.text_layers,
        )

        object.__setattr__(self, "_forward_model_ref", _resolve_forward_model(model))
        self._configure_parameter_training()
        if self.gradient_checkpointing:
            _enable_hf_gradient_checkpointing(self.model)
        # Preserve the historical eval-mode construction contract.  Calling
        # ``adapter.train()`` later enables ordinary train mode when requested.
        self.train(False)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | None = None,
        *,
        worldground3d_config: WorldGround3DConfig | None = None,
        revision: str | None = None,
        torch_dtype: torch.dtype | str | None = torch.bfloat16,
        processor: Any | None = None,
        load_processor: bool = True,
        selected_layer_ids: Sequence[int] | None = None,
        trainable: bool = False,
        gradient_checkpointing: bool = False,
        **model_kwargs: Any,
    ) -> "FrozenQwen35Adapter":
        """Lazily import Transformers and load the official multimodal class."""

        from .fla_compat import configure_blackwell_chunk_o
        configure_blackwell_chunk_o()
        if model_kwargs.get("attn_implementation") == "flash_attention_4":
            from .attention_runtime import configure_flash_attention_4
            configure_flash_attention_4()

        if worldground3d_config is None:
            worldground3d_config = WorldGround3DConfig()
        model_name_or_path = model_name_or_path or worldground3d_config.qwen_model_id
        revision = revision if revision is not None else worldground3d_config.qwen_revision

        try:
            import transformers
        except ImportError as error:
            raise ImportError(
                "Qwen3.5 requires a Transformers release containing "
                "AutoModelForMultimodalLM/Qwen3_5ForConditionalGeneration"
            ) from error

        loader = getattr(transformers, "AutoModelForMultimodalLM", None)
        if loader is None:
            loader = getattr(transformers, "Qwen3_5ForConditionalGeneration", None)
        if loader is None:
            raise ImportError(
                "installed Transformers does not provide Qwen3.5 multimodal "
                "loading; install the pinned Qwen3.5-compatible release"
            )

        load_kwargs = dict(model_kwargs)
        if revision is not None:
            load_kwargs.setdefault("revision", revision)
        load_kwargs.setdefault(
            "trust_remote_code",
            bool(worldground3d_config.qwen_trust_remote_code),
        )
        if torch_dtype is not None:
            # Current Transformers names this argument ``dtype``.  The narrow
            # retry below keeps the adapter usable with the preceding API name.
            load_kwargs.setdefault("dtype", torch_dtype)
        try:
            model = loader.from_pretrained(model_name_or_path, **load_kwargs)
        except TypeError as error:
            if "dtype" not in load_kwargs or "dtype" not in str(error):
                raise
            legacy_kwargs = dict(load_kwargs)
            legacy_kwargs["torch_dtype"] = legacy_kwargs.pop("dtype")
            model = loader.from_pretrained(model_name_or_path, **legacy_kwargs)

        if model_kwargs.get("attn_implementation") == "flash_attention_4":
            from .attention_runtime import validate_flash_attention_4
            validate_flash_attention_4(model.config)

        if worldground3d_config.qwen_use_liger_kernel:
            _apply_qwen35_liger_kernels(model)

        if processor is None and load_processor:
            processor_loader = getattr(transformers, "AutoProcessor", None)
            if processor_loader is None:
                raise ImportError("installed Transformers does not provide AutoProcessor")
            processor_kwargs: dict[str, Any] = {}
            if revision is not None:
                processor_kwargs["revision"] = revision
            processor_kwargs["trust_remote_code"] = bool(
                worldground3d_config.qwen_trust_remote_code
            )
            processor = processor_loader.from_pretrained(
                model_name_or_path,
                **processor_kwargs,
            )

        resolved_revision = revision or getattr(
            getattr(model, "config", None), "_commit_hash", None
        )
        return cls(
            model,
            processor=processor,
            selected_layer_ids=selected_layer_ids,
            bridge_layers=worldground3d_config.bridge_layers,
            worldground3d_config=worldground3d_config,
            model_id=model_name_or_path,
            revision=resolved_revision,
            trainable=trainable,
            gradient_checkpointing=gradient_checkpointing,
        )

    def train(self, mode: bool = True) -> "FrozenQwen35Adapter":
        """Honor train mode only for an explicitly trainable backbone."""

        resolved_mode = bool(mode) if self.trainable else False
        super().train(resolved_mode)
        self.model.train(resolved_mode)
        return self

    def _configure_parameter_training(self) -> None:
        """Train the base multimodal model but not generation-only heads."""

        self.model.requires_grad_(False)
        if not self.trainable:
            return

        lora_rank = int(
            self.worldground3d_config.qwen_lora_rank
            if self.worldground3d_config is not None
            else 0
        )
        if lora_rank:
            _inject_all_linear_lora(
                self._forward_model_ref,
                rank=lora_rank,
                alpha=float(self.worldground3d_config.qwen_lora_alpha),
                dropout=float(self.worldground3d_config.qwen_lora_dropout),
            )
            return

        self._forward_model_ref.requires_grad_(True)
        output_embeddings = _resolve_output_embeddings(self.model)
        if output_embeddings is not None:
            base_parameter_ids = {
                id(parameter) for parameter in self._forward_model_ref.parameters()
            }
            for parameter in output_embeddings.parameters():
                # Preserve a tied input embedding if a checkpoint uses one;
                # an independent top-level LM head remains frozen.
                if id(parameter) not in base_parameter_ids:
                    parameter.requires_grad_(False)
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        return_last_hidden_state: bool = True,
        cu_seqlens: Any | None = None,
        sample_boundaries: Any | None = None,
        **model_inputs: Any,
    ) -> FrozenQwen35Output:
        """Return row-aligned features, optionally packing only the Qwen pass.

        External legacy packing remains forbidden.  The internal padding-free
        path owns all Qwen3.5 boundaries and resets FlashAttention, Gated
        DeltaNet, and causal-conv state before restoring detector batch rows.
        """

        _reject_unsafe_packing(
            cu_seqlens=cu_seqlens,
            sample_boundaries=sample_boundaries,
            model_inputs=model_inputs,
        )
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
            raise ValueError(
                "Qwen3.5 input_ids must have shape [B,L] with one sample per row"
            )
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            if attention_mask.ndim != 2 or attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "Qwen3.5 attention_mask must be [B,L]; dense/block-packed "
                    f"masks are unsafe, got {tuple(attention_mask.shape)}"
                )
            attention_mask = attention_mask.to(
                device=input_ids.device,
                dtype=torch.bool,
            )

        call_inputs = dict(model_inputs)
        if call_inputs.pop("past_key_values", None) is not None:
            raise ValueError(
                "past_key_values is forbidden: every WorldGround3D sample must run "
                "from a fresh Qwen3.5 hybrid recurrent state"
            )
        call_inputs.pop("labels", None)
        call_inputs.pop("output_hidden_states", None)
        use_online_packing = self.online_packing and int(input_ids.shape[0]) > 1
        if not use_online_packing:
            call_inputs["input_ids"] = input_ids
            call_inputs["attention_mask"] = attention_mask
            call_inputs["use_cache"] = False
            forward_model = self._forward_model_ref
            _set_supported_default(
                forward_model, call_inputs, "output_hidden_states", False
            )
            _set_supported_default(forward_model, call_inputs, "return_dict", True)

        captured: dict[int, torch.Tensor] = {}
        handles = []
        for layer_id in dict.fromkeys(self.layer_ids):
            layer = self._layers[layer_id]

            def capture_hook(
                _module: nn.Module,
                _inputs: tuple[Any, ...],
                output: Any,
                *,
                index: int = layer_id,
            ) -> None:
                hidden = _extract_hidden_tensor(
                    output,
                    name=f"Qwen3.5 layer {index} output",
                )
                captured[index] = hidden if self.trainable else hidden.detach()

            handles.append(layer.register_forward_hook(capture_hook))

        if not self.trainable:
            self.model.eval()
        try:
            context = nullcontext() if self.trainable else torch.no_grad()
            with context:
                if use_online_packing:
                    outputs, packed_lengths = _run_padding_free_qwen35(
                        self._forward_model_ref,
                        self._language_model,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        model_inputs=call_inputs,
                    )
                else:
                    outputs = forward_model(**call_inputs)
                    packed_lengths = None
        finally:
            for handle in handles:
                handle.remove()

        missing = [layer_id for layer_id in self.layer_ids if layer_id not in captured]
        if missing:
            raise RuntimeError(
                f"Qwen3.5 forward did not execute selected layers {missing}"
            )
        selected = tuple(captured[layer_id] for layer_id in self.layer_ids)
        if packed_lengths is not None:
            selected = tuple(
                _restore_padded_rows(hidden, packed_lengths) for hidden in selected
            )
        for layer_id, hidden in zip(self.layer_ids, selected):
            _validate_hidden_shape(
                hidden,
                input_ids=input_ids,
                hidden_width=self.spec.text_width,
                name=f"selected layer {layer_id}",
                require_detached=not self.trainable,
            )

        last_hidden = None
        if return_last_hidden_state:
            last_hidden = _extract_hidden_tensor(
                outputs,
                name="Qwen3.5 base-model output",
            )
            if not self.trainable:
                last_hidden = last_hidden.detach()
            if packed_lengths is not None:
                last_hidden = _restore_padded_rows(last_hidden, packed_lengths)
            _validate_hidden_shape(
                last_hidden,
                input_ids=input_ids,
                hidden_width=self.spec.text_width,
                name="last_hidden_state",
                require_detached=not self.trainable,
            )
        else:
            # The detector consumes only selected hook outputs.  Release the
            # final Qwen tensor (and downstream autograd graph when trainable)
            # before allocating decoder activations.
            del outputs
        return FrozenQwen35Output(
            selected_hidden_states=selected,
            attention_mask=attention_mask.detach(),
            last_hidden_state=last_hidden,
            layer_ids=self.layer_ids,
        )


def _inject_all_linear_lora(
    module: nn.Module,
    *,
    rank: int,
    alpha: float,
    dropout: float,
) -> int:

    targets = [
        (name, child)
        for name, child in module.named_modules()
        if name and isinstance(child, nn.Linear)
    ]
    if not targets:
        raise ValueError("Qwen all-linear LoRA found no Linear modules")
    for name, child in targets:
        parent_name, _, leaf_name = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        parent._modules[leaf_name] = LoRALinear(
            child,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
    return len(targets)


def _apply_qwen35_liger_kernels(model: nn.Module) -> None:
    try:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
    except ImportError:
        import warnings

        warnings.warn(
            "liger-kernel is not installed; falling back to the Transformers "
            "RMSNorm/SwiGLU implementations (validated with liger-kernel==0.8.2)",
            stacklevel=2,
        )
        return
    apply_liger_kernel_to_qwen3_5(
        model=model,
        rope=False,
        rms_norm=True,
        swiglu=True,
        cross_entropy=False,
        fused_linear_cross_entropy=False,
    )


def _run_padding_free_qwen35(
    base_model: nn.Module,
    language_model: nn.Module,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    model_inputs: Mapping[str, Any],
) -> tuple[Any, tuple[int, ...]]:
    """Pack valid tokens, run Qwen text once, and retain sample boundaries."""

    lengths_tensor = attention_mask.sum(dim=-1, dtype=torch.int64)
    if bool((lengths_tensor <= 0).any().item()):
        raise ValueError("Qwen3.5 online packing cannot pack an empty sample")
    lengths = tuple(int(value) for value in lengths_tensor.tolist())
    expected_mask = (
        torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
        < lengths_tensor[:, None]
    )
    if not torch.equal(attention_mask, expected_mask):
        raise ValueError("Qwen3.5 online packing requires right-padded token rows")

    packed_input_ids = torch.cat(
        [input_ids[index, :length] for index, length in enumerate(lengths)],
        dim=0,
    ).unsqueeze(0)
    packed_model_inputs = dict(model_inputs)
    supplied_position_ids = packed_model_inputs.pop("position_ids", None)

    mrope_position_ids = supplied_position_ids
    if mrope_position_ids is None:
        compute_positions = getattr(base_model, "compute_3d_position_ids", None)
        if not callable(compute_positions):
            raise RuntimeError(
                "loaded Qwen3.5 base model cannot compute multimodal position ids"
            )
        mrope_position_ids = compute_positions(
            input_ids=input_ids,
            inputs_embeds=None,
            image_grid_thw=packed_model_inputs.get("image_grid_thw"),
            video_grid_thw=packed_model_inputs.get("video_grid_thw"),
            attention_mask=attention_mask,
            past_key_values=None,
            mm_token_type_ids=packed_model_inputs.get("mm_token_type_ids"),
        )
    mrope_position_ids = _normalize_mrope_positions(
        mrope_position_ids,
        input_ids=input_ids,
    )
    packed_mrope = torch.cat(
        [
            mrope_position_ids[:, index, :length]
            for index, length in enumerate(lengths)
        ],
        dim=-1,
    ).unsqueeze(1)
    packed_text_positions = torch.cat(
        [
            torch.arange(length, device=input_ids.device, dtype=input_ids.dtype)
            for length in lengths
        ],
        dim=0,
    ).view(1, 1, -1)
    packed_position_ids = torch.cat(
        (packed_text_positions, packed_mrope.to(dtype=input_ids.dtype)), dim=0
    )

    for name, value in tuple(packed_model_inputs.items()):
        if (
            torch.is_tensor(value)
            and value.ndim == 2
            and tuple(value.shape) == tuple(input_ids.shape)
        ):
            packed_model_inputs[name] = torch.cat(
                [value[index, :length] for index, length in enumerate(lengths)],
                dim=0,
            ).unsqueeze(0)

    get_embeddings = getattr(base_model, "get_input_embeddings", None)
    if not callable(get_embeddings):
        raise RuntimeError("loaded Qwen3.5 base model has no input embeddings")
    inputs_embeds = get_embeddings()(packed_input_ids)

    pixel_values = packed_model_inputs.get("pixel_values")
    image_grid_thw = packed_model_inputs.get("image_grid_thw")
    image_features = None
    if pixel_values is not None:
        get_image_features = getattr(base_model, "get_image_features", None)
        if not callable(get_image_features) or image_grid_thw is None:
            raise RuntimeError("Qwen3.5 image packing requires image feature helpers")
        image_outputs = get_image_features(
            pixel_values,
            image_grid_thw,
            return_dict=True,
        )
        image_features = torch.cat(image_outputs.pooler_output, dim=0).to(
            device=inputs_embeds.device,
            dtype=inputs_embeds.dtype,
        )

    pixel_values_videos = packed_model_inputs.get("pixel_values_videos")
    video_grid_thw = packed_model_inputs.get("video_grid_thw")
    video_features = None
    if pixel_values_videos is not None:
        get_video_features = getattr(base_model, "get_video_features", None)
        if not callable(get_video_features) or video_grid_thw is None:
            raise RuntimeError("Qwen3.5 video packing requires video feature helpers")
        video_kwargs = {}
        if packed_model_inputs.get("second_per_grid_ts") is not None:
            video_kwargs["second_per_grid_ts"] = packed_model_inputs[
                "second_per_grid_ts"
            ]
        video_outputs = get_video_features(
            pixel_values_videos,
            video_grid_thw,
            return_dict=True,
            **video_kwargs,
        )
        video_features = torch.cat(video_outputs.pooler_output, dim=0).to(
            device=inputs_embeds.device,
            dtype=inputs_embeds.dtype,
        )

    if image_features is not None or video_features is not None:
        get_placeholder_mask = getattr(base_model, "get_placeholder_mask", None)
        if not callable(get_placeholder_mask):
            raise RuntimeError("Qwen3.5 packing requires placeholder-mask support")
        image_mask, video_mask = get_placeholder_mask(
            packed_input_ids,
            inputs_embeds=inputs_embeds,
            image_features=image_features,
            video_features=video_features,
        )
        if image_features is not None:
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_features)
        if video_features is not None:
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_features)

    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    cu_seq_lens = torch.tensor(
        boundaries,
        device=input_ids.device,
        dtype=torch.int32,
    )
    seq_idx = torch.cat(
        [
            torch.full(
                (length,), index, device=input_ids.device, dtype=torch.int32
            )
            for index, length in enumerate(lengths)
        ],
        dim=0,
    ).unsqueeze(0)
    outputs = language_model(
        input_ids=None,
        inputs_embeds=inputs_embeds,
        position_ids=packed_position_ids,
        attention_mask=None,
        past_key_values=None,
        use_cache=False,
        output_hidden_states=False,
        return_dict=True,
        cu_seq_lens_q=cu_seq_lens,
        seq_idx=seq_idx,
    )
    return outputs, lengths


def _normalize_mrope_positions(
    position_ids: Any,
    *,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    if position_ids is None:
        base = torch.arange(
            input_ids.shape[1], device=input_ids.device, dtype=input_ids.dtype
        )
        return base.view(1, 1, -1).expand(3, input_ids.shape[0], -1)
    position_ids = torch.as_tensor(position_ids, device=input_ids.device)
    if position_ids.ndim == 2 and tuple(position_ids.shape) == tuple(input_ids.shape):
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
    if position_ids.ndim != 3 or tuple(position_ids.shape[1:]) != tuple(
        input_ids.shape
    ):
        raise ValueError(
            "Qwen3.5 position_ids must be [3|4,B,L] for online packing, got "
            f"{tuple(position_ids.shape)}"
        )
    if int(position_ids.shape[0]) == 4:
        position_ids = position_ids[1:]
    if int(position_ids.shape[0]) != 3:
        raise ValueError("Qwen3.5 online packing requires three M-RoPE axes")
    return position_ids


def _restore_padded_rows(
    packed_hidden: torch.Tensor,
    lengths: Sequence[int],
) -> torch.Tensor:
    if packed_hidden.ndim != 3 or int(packed_hidden.shape[0]) != 1:
        raise ValueError(
            "packed Qwen3.5 hidden state must be [1,total_tokens,H], got "
            f"{tuple(packed_hidden.shape)}"
        )
    if int(packed_hidden.shape[1]) != sum(int(length) for length in lengths):
        raise ValueError("packed Qwen3.5 hidden state does not match sample boundaries")
    rows = torch.split(packed_hidden[0], tuple(int(length) for length in lengths))
    return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)


def _resolve_language_model(model: nn.Module) -> nn.Module:
    candidates = (
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "language_model", None),
        getattr(model, "model", None),
        model,
    )
    for candidate in candidates:
        if isinstance(candidate, nn.Module) and hasattr(candidate, "layers"):
            return candidate
    raise ValueError("could not locate Qwen3.5 language_model.layers")


def _resolve_language_layers(language_model: nn.Module) -> tuple[nn.Module, ...]:
    layers = getattr(language_model, "layers", None)
    if not isinstance(layers, (nn.ModuleList, list, tuple)) or not layers:
        raise ValueError("Qwen3.5 language model has no decoder layers")
    if not all(isinstance(layer, nn.Module) for layer in layers):
        raise TypeError("Qwen3.5 language_model.layers contains a non-module")
    return tuple(layers)


def _resolve_forward_model(model: nn.Module) -> nn.Module:
    base = getattr(model, "model", None)
    if isinstance(base, nn.Module):
        return base
    return model


def _resolve_output_embeddings(model: nn.Module) -> nn.Module | None:
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        output = getter()
        if isinstance(output, nn.Module):
            return output
    output = getattr(model, "lm_head", None)
    return output if isinstance(output, nn.Module) else None


def _enable_hf_gradient_checkpointing(model: nn.Module) -> None:
    """Enable the official HF path, preferring non-reentrant checkpointing."""

    enable = getattr(model, "gradient_checkpointing_enable", None)
    if not callable(enable):
        raise RuntimeError(
            "Qwen3.5 gradient_checkpointing=True was requested, but the loaded "
            "Transformers model does not expose gradient_checkpointing_enable()"
        )
    try:
        enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        # Older compatible Transformers builds expose the official switch but
        # not its keyword configuration.  Enabling it remains preferable to
        # silently running without activation checkpointing.
        try:
            enable()
        except Exception as error:
            raise RuntimeError(
                "failed to enable Qwen3.5 Hugging Face gradient checkpointing"
            ) from error
    except Exception as error:
        raise RuntimeError(
            "failed to enable Qwen3.5 Hugging Face gradient checkpointing"
        ) from error

def _validate_layer_ids(
    layer_ids: Sequence[int],
    *,
    num_layers: int,
) -> tuple[int, ...]:
    if isinstance(layer_ids, str) or not isinstance(layer_ids, Sequence):
        raise TypeError("selected_layer_ids must be a sequence of integers")
    resolved = tuple(int(layer_id) for layer_id in layer_ids)
    if not resolved:
        raise ValueError("selected_layer_ids must be non-empty")
    invalid = [layer_id for layer_id in resolved if layer_id < 0 or layer_id >= num_layers]
    if invalid:
        raise ValueError(
            f"selected Qwen3.5 layers are out of range: {invalid}; layers={num_layers}"
        )
    if len(set(resolved)) != len(resolved):
        raise ValueError(
            "selected_layer_ids must contain distinct Qwen3.5 layers, got "
            f"{resolved}"
        )
    return resolved


def _extract_hidden_tensor(output: Any, *, name: str) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, Mapping):
        for key in ("last_hidden_state", "hidden_states", "hidden_state"):
            value = output.get(key)
            if torch.is_tensor(value):
                return value
    for key in ("last_hidden_state", "hidden_state"):
        value = getattr(output, key, None)
        if torch.is_tensor(value):
            return value
    if isinstance(output, (tuple, list)):
        for value in output:
            if torch.is_tensor(value):
                return value
    raise RuntimeError(f"{name} did not contain a hidden-state tensor")


def _validate_hidden_shape(
    hidden: torch.Tensor,
    *,
    input_ids: torch.Tensor,
    hidden_width: int,
    name: str,
    require_detached: bool,
) -> None:
    expected = (*input_ids.shape, int(hidden_width))
    if tuple(hidden.shape) != expected:
        raise ValueError(f"{name} must have shape {expected}, got {tuple(hidden.shape)}")
    if require_detached and (hidden.requires_grad or hidden.grad_fn is not None):
        raise RuntimeError(f"{name} was not detached from the frozen teacher")


def _reject_unsafe_packing(
    *,
    cu_seqlens: Any,
    sample_boundaries: Any,
    model_inputs: Mapping[str, Any],
) -> None:
    if cu_seqlens is not None or sample_boundaries is not None:
        raise ValueError(
            "Qwen3.5 hybrid recurrent layers do not support concatenated-sample "
            "packing; place each sample in an independent padded batch row"
        )
    unsafe_names = (
        "cu_seqlens",
        "cu_seq_lens",
        "packed_sample_boundaries",
        "sample_boundaries",
        "document_ids",
    )
    present = [name for name in unsafe_names if model_inputs.get(name) is not None]
    if present:
        raise ValueError(
            "unsafe Qwen3.5 packed-sequence fields were provided: "
            f"{present}; recurrent state cannot be reset by an attention mask"
        )


def _set_supported_default(
    module: nn.Module,
    kwargs: dict[str, Any],
    name: str,
    value: Any,
) -> None:
    if name in kwargs:
        return
    try:
        signature = inspect.signature(module.forward)
    except (TypeError, ValueError):
        return
    accepts_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_kwargs or name in signature.parameters:
        kwargs[name] = value


__all__ = ["FrozenQwen35Adapter", "FrozenQwen35Output"]
