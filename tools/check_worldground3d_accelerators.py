#!/usr/bin/env python3
"""Fail loudly unless the Qwen3.5 training fast paths are usable."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import sys

from packaging.version import Version


def _require_import(module_name: str, purpose: str):
    try:
        return importlib.import_module(module_name)
    except Exception as error:
        raise RuntimeError(
            f"cannot import {module_name!r} ({purpose}): {error}"
        ) from error


def _check_qwen_linear_attention() -> None:
    _require_import("causal_conv1d", "Qwen3.5 short convolution")
    _require_import("fla", "Qwen3.5 flash linear attention")
    gated_delta_rule = _require_import(
        "fla.ops.gated_delta_rule", "Qwen3.5 Gated DeltaNet"
    )
    for name in ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"):
        if not callable(getattr(gated_delta_rule, name, None)):
            raise RuntimeError(f"fla.ops.gated_delta_rule.{name} is unavailable")

    transformers_utils = _require_import(
        "transformers.utils", "Qwen3.5 optional-kernel detection"
    )
    for check_name, package_name in (
        ("is_causal_conv1d_available", "causal-conv1d"),
        ("is_flash_linear_attention_available", "flash-linear-attention"),
    ):
        availability_check = getattr(transformers_utils, check_name, None)
        if not callable(availability_check) or not bool(availability_check()):
            raise RuntimeError(
                f"Transformers reports that {package_name} is unavailable"
            )

    modeling = _require_import(
        "transformers.models.qwen3_next.modeling_qwen3_next",
        "Qwen3.5 hybrid backbone",
    )
    # Transformers before its kernel-dispatch migration exposes one combined
    # fast-path flag. Newer releases decorate the individual fallback
    # functions and intentionally omit that module variable.
    legacy_fast_path = getattr(modeling, "is_fast_path_available", None)
    if legacy_fast_path is not None and not bool(legacy_fast_path):
        raise RuntimeError(
            "Transformers reports that the Qwen3.5 Gated DeltaNet fast path "
            "is unavailable; check flash-linear-attention and causal-conv1d"
        )


def _check_liger() -> None:
    liger = _require_import("liger_kernel", "Qwen3.5 Liger kernels")
    transformers = _require_import(
        "liger_kernel.transformers", "Qwen3.5 Liger integration"
    )
    if not callable(getattr(transformers, "apply_liger_kernel_to_qwen3_5", None)):
        raise RuntimeError("Liger does not provide Qwen3.5 patching support")
    version = importlib.metadata.version("liger-kernel")
    if Version(str(version)) < Version("0.7.0"):
        raise RuntimeError(f"liger-kernel>=0.7.0 is required, found {version}")


def _check_flash_attention_import(*, require_transformers_dispatch: bool) -> None:
    flash_attn = _require_import("flash_attn", "FlashAttention-2")
    interface = _require_import("flash_attn.flash_attn_interface", "FlashAttention-2")
    if not callable(getattr(interface, "flash_attn_func", None)):
        raise RuntimeError("flash_attn.flash_attn_func is unavailable")
    if not getattr(flash_attn, "__version__", None):
        raise RuntimeError("flash_attn does not expose a package version")
    if require_transformers_dispatch:
        transformers_utils = _require_import(
            "transformers.utils", "Transformers FlashAttention-2 dispatch"
        )
        availability_check = getattr(
            transformers_utils, "is_flash_attn_2_available", None
        )
        if not callable(availability_check) or not bool(availability_check()):
            raise RuntimeError(
                "Transformers reports that FlashAttention-2 is unavailable"
            )


def _check_cuda(min_gpus: int) -> None:
    torch = _require_import("torch", "CUDA training")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA")
    if torch.cuda.device_count() < min_gpus:
        raise RuntimeError(
            f"requested {min_gpus} GPUs, but PyTorch sees {torch.cuda.device_count()}"
        )
    if not torch.backends.cuda.flash_sdp_enabled():
        raise RuntimeError("PyTorch CUDA Flash-SDPA is disabled")

    major, minor = torch.cuda.get_device_capability(0)
    if major < 8:
        raise RuntimeError(
            "WorldGround3D BF16 FlashAttention training requires Ampere or newer; "
            f"GPU 0 has compute capability {major}.{minor}"
        )

    # Force the CUDA Flash-SDPA backend on a representative BF16 operation.
    # This catches driver/toolkit/architecture mismatches before model loading.
    functional = _require_import("torch.nn.functional", "CUDA Flash-SDPA")
    attention = _require_import("torch.nn.attention", "CUDA Flash-SDPA")
    query = torch.randn(1, 2, 16, 64, device="cuda", dtype=torch.bfloat16)
    with attention.sdpa_kernel(attention.SDPBackend.FLASH_ATTENTION):
        output = functional.scaled_dot_product_attention(query, query, query)
    if output.shape != query.shape or not bool(torch.isfinite(output).all().item()):
        raise RuntimeError("CUDA Flash-SDPA smoke test returned an invalid result")

    # Exercise the external kernels as well as importing them. Triton/CUDA ABI
    # errors often appear only on the first real launch.
    causal_conv1d = _require_import("causal_conv1d", "Qwen3.5 short convolution")
    conv_input = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16)
    conv_weight = torch.randn(64, 4, device="cuda", dtype=torch.bfloat16)
    conv_bias = torch.randn(64, device="cuda", dtype=torch.bfloat16)
    conv_output = causal_conv1d.causal_conv1d_fn(
        conv_input, conv_weight, conv_bias, activation="silu"
    )
    if not bool(torch.isfinite(conv_output).all().item()):
        raise RuntimeError("causal-conv1d smoke test returned non-finite values")

    gated_delta_rule = _require_import(
        "fla.ops.gated_delta_rule", "Qwen3.5 Gated DeltaNet"
    )
    q = torch.randn(2, 128, 4, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    g = -torch.nn.functional.softplus(
        torch.randn(2, 128, 4, device="cuda", dtype=torch.float32)
    )
    beta = torch.sigmoid(
        torch.randn(2, 128, 4, device="cuda", dtype=torch.float32)
    )
    gdn_result = gated_delta_rule.chunk_gated_delta_rule(q, k, v, g, beta)
    gdn_output = gdn_result[0] if isinstance(gdn_result, tuple) else gdn_result
    if not bool(torch.isfinite(gdn_output).all().item()):
        raise RuntimeError("FLA Gated DeltaNet smoke test returned non-finite values")

    flash_interface = _require_import(
        "flash_attn.flash_attn_interface", "FlashAttention-2"
    )
    flash_output = flash_interface.flash_attn_func(q, k, v, causal=False)
    if not bool(torch.isfinite(flash_output).all().item()):
        raise RuntimeError("FlashAttention-2 smoke test returned non-finite values")

    bert_padding = _require_import(
        "flash_attn.bert_padding", "FlashAttention-2 variable-length padding"
    )
    query_keep = torch.ones(2, 96, device="cuda", dtype=torch.bool)
    query_keep[1, 81:] = False
    memory_keep = torch.ones(2, 128, device="cuda", dtype=torch.bool)
    memory_keep[1, 93:] = False
    varlen_q = torch.randn(
        2,
        96,
        4,
        32,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    varlen_memory = torch.randn(
        2,
        128,
        4,
        32,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    q_unpadded, indices, cu_query, max_query, _ = bert_padding.unpad_input(
        varlen_q,
        query_keep,
    )
    memory_unpadded, _, cu_memory, max_memory, _ = bert_padding.unpad_input(
        varlen_memory,
        memory_keep,
    )
    varlen_output = flash_interface.flash_attn_varlen_func(
        q_unpadded,
        memory_unpadded,
        memory_unpadded,
        cu_query,
        cu_memory,
        max_query,
        max_memory,
        causal=False,
    )
    padded_output = bert_padding.pad_input(
        varlen_output,
        indices,
        2,
        96,
    )
    padded_output.float().square().mean().backward()
    if (
        varlen_q.grad is None
        or varlen_memory.grad is None
        or not bool(torch.isfinite(varlen_q.grad).all().item())
        or not bool(torch.isfinite(varlen_memory.grad).all().item())
    ):
        raise RuntimeError(
            "FlashAttention-2 varlen smoke test returned an invalid gradient"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imports-only", action="store_true")
    parser.add_argument("--min-gpus", type=int, default=1)
    args = parser.parse_args()
    if args.min_gpus <= 0:
        parser.error("--min-gpus must be positive")
    if sys.version_info < (3, 10):
        raise RuntimeError(
            "Qwen3.5 WorldGround3D requires Python 3.10 or newer; "
            f"found {sys.version.split()[0]}"
        )

    _check_qwen_linear_attention()
    _check_liger()
    _check_flash_attention_import(
        require_transformers_dispatch=not args.imports_only
    )
    if not args.imports_only:
        _check_cuda(args.min_gpus)

    torch = _require_import("torch", "version reporting")
    transformers = _require_import("transformers", "version reporting")
    fla = _require_import("fla", "version reporting")
    flash_attn = _require_import("flash_attn", "version reporting")
    _require_import("liger_kernel", "version reporting")
    liger_version = importlib.metadata.version("liger-kernel")
    print(
        "WORLDGROUND3D_ACCELERATORS_OK "
        f"python={sys.version.split()[0]} torch={torch.__version__} "
        f"cuda={torch.version.cuda} transformers={transformers.__version__} "
        f"fla={getattr(fla, '__version__', 'unknown')} "
        f"flash_attn={flash_attn.__version__} "
        f"liger={liger_version}",
        flush=True,
    )


if __name__ == "__main__":
    main()
