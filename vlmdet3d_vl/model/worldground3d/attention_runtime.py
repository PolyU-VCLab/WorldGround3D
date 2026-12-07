"""Load native Qwen FA4 alongside the decoder's existing FA2 installation."""

from __future__ import annotations

import importlib.metadata as metadata
import json
import os
from pathlib import Path
import site
import sys


def configure_flash_attention_4() -> None:
    """Process an optional pinned overlay before Transformers loads FA4."""
    overlay = os.environ.get("WORLDGROUND3D_FA4_PATH")
    if overlay:
        root = Path(overlay).resolve()
        if str(root) not in [str(Path(p).resolve()) for p in sys.path if p]:
            raise RuntimeError(
                "WORLDGROUND3D_FA4_PATH must be on PYTHONPATH before Python starts"
            )
        if not (root / "flash_attn/cute").is_dir():
            raise RuntimeError(f"Missing FlashAttention 4 runtime: {root}")
        site.addsitedir(str(root))  # CuTe DSL uses a .pth file.
        import flash_attn

        path = str(root / "flash_attn")
        if path not in flash_attn.__path__:
            flash_attn.__path__.insert(0, path)

    cache = (
        Path("/tmp")
        / f"worldground3d-fa4-{os.environ.get('SLURM_JOB_ID', os.getuid())}"
        / f"rank{os.environ.get('RANK', '0')}"
    )
    os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
    os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", str(cache / "cute"))
    os.environ.setdefault("TVM_FFI_CACHE_DIR", str(cache / "tvm"))
    from transformers.utils import is_flash_attn_4_available

    if not is_flash_attn_4_available():
        raise RuntimeError(
            "Requested flash_attention_4 is unavailable; check the pinned runtime and GPU"
        )


def validate_flash_attention_4(config) -> None:
    """Reject an unintended backend or attention-dropout change."""
    for name in ("text_config", "vision_config"):
        child = getattr(config, name)
        if getattr(child, "attention_dropout", 0.0) != 0.0:
            raise ValueError(f"FA4 requires zero Qwen {name} attention_dropout")
        if child._attn_implementation != "flash_attention_4":
            raise RuntimeError(f"Qwen {name} did not select flash_attention_4")
    if os.environ.get("RANK", "0") == "0":
        import flash_attn.cute

        versions = {
            name: metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "flash-attn",
                "flash-attn-4",
                "flash-linear-attention",
            )
        }
        print(
            "QWEN_ATTENTION_RUNTIME "
            + json.dumps(
                dict(
                    backend="flash_attention_4",
                    source=flash_attn.cute.__file__,
                    versions=versions,
                )
            ),
            flush=True,
        )
