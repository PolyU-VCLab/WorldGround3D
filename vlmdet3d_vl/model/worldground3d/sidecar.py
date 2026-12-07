# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

import filecmp
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from .config import WorldGround3DConfig


SIDECAR_CONFIG_NAME = "worldground3d_config.json"
SIDECAR_MANIFEST_NAME = "worldground3d_manifest.json"
SIDECAR_SAFE_WEIGHTS_NAME = "worldground3d.safetensors"
SIDECAR_BIN_WEIGHTS_NAME = "worldground3d.bin"
CURRENT_SIDECAR_FORMAT = "worldground3d-sidecar-v1"


# Files consumed by the Qwen model, tokenizer and multimodal processor.
_BACKBONE_FILES = (
    "config.json", "generation_config.json", "processor_config.json",
    "preprocessor_config.json", "video_preprocessor_config.json", "image_processor_config.json",
    "tokenizer*.json", "tokenizer.model", "vocab.json", "merges.txt", "added_tokens.json",
    "special_tokens_map.json", "chat_template.json", "chat_template.jinja", "chat_templates/*.jinja",
    "model*.safetensors", "model.safetensors.index.json",
    "pytorch_model*.bin", "pytorch_model.bin.index.json", "LICENSE*", "NOTICE*",
)


def bundle_qwen_backbone(model_id: str, revision: str | None, output: Path) -> None:
    """Publish the original backbone files used before applying the trainable sidecar."""
    source = Path(model_id)
    if not source.is_dir():
        from huggingface_hub import snapshot_download

        source = Path(snapshot_download(model_id, revision=revision, allow_patterns=list(_BACKBONE_FILES)))
    files = {p.relative_to(source) for pat in _BACKBONE_FILES for p in source.glob(pat) if p.is_file()}
    if Path("config.json") not in files or not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise FileNotFoundError(f"Missing Qwen config or weights in {source}")
    for index in (p for p in files if p.name.endswith(".index.json")):
        required = set(json.loads((source / index).read_text())["weight_map"].values())
        missing = required - {p.as_posix() for p in files}
        if missing:
            raise FileNotFoundError(f"Missing Qwen weight shards in {source}: {sorted(missing)}")

    destination = output / "backbone"
    if source.resolve() == destination.resolve():
        return
    output.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=output, prefix=".qwen-export-") as tmp:
            staged = Path(tmp) / "backbone"
            for rel in sorted(files):
                target = staged / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / rel, target)
            try:
                staged.rename(destination)
                return
            except OSError:
                if not destination.is_dir():
                    raise
    # Repeated and concurrent exports may share an already complete backbone.
    existing = {p.relative_to(destination) for pat in _BACKBONE_FILES
                for p in destination.glob(pat) if p.is_file()}
    if existing != files or any(
        not filecmp.cmp(source / rel, destination / rel, shallow=False) for rel in files
    ):
        raise FileExistsError(f"Backbone at {destination} differs from {source}")


def save_worldground3d_sidecar(
    model: nn.Module,
    output_directory: str | Path,
    *,
    config: Mapping[str, Any],
    manifest: Mapping[str, Any],
    safe_serialization: bool = True,
) -> Path:
    """Save only trainable state plus reproducibility metadata."""

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / SIDECAR_CONFIG_NAME, dict(config))
    _write_json(output / SIDECAR_MANIFEST_NAME, dict(manifest))
    state = trainable_state_dict(model)
    if not state:
        raise ValueError("WorldGround3D sidecar contains no trainable parameters")
    if safe_serialization:
        try:
            from safetensors.torch import save_file

            target = output / SIDECAR_SAFE_WEIGHTS_NAME
            save_file(state, str(target))
            alternate = output / SIDECAR_BIN_WEIGHTS_NAME
            if alternate.exists():
                alternate.unlink()
            return target
        except ImportError as error:
            raise RuntimeError(
                "safe_serialization=True requires safetensors"
            ) from error
    target = output / SIDECAR_BIN_WEIGHTS_NAME
    torch.save(state, target)
    alternate = output / SIDECAR_SAFE_WEIGHTS_NAME
    if alternate.exists():
        alternate.unlink()
    return target


def load_worldground3d_sidecar(
    model: nn.Module,
    directory: str | Path,
    *,
    expected_manifest: Mapping[str, Any] | None = None,
    expected_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate metadata and restore every trainable parameter strictly."""

    root = Path(directory)
    manifest_path = root / SIDECAR_MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing WorldGround3D manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_format = manifest.get("format")
    if actual_format != CURRENT_SIDECAR_FORMAT:
        raise ValueError(
            "unsupported WorldGround3D sidecar format: "
            f"got {actual_format!r}, expected {CURRENT_SIDECAR_FORMAT!r}"
        )
    if expected_manifest is not None:
        _validate_manifest(expected_manifest, manifest)
    config_path = root / SIDECAR_CONFIG_NAME
    if not config_path.exists():
        raise FileNotFoundError(f"missing WorldGround3D config: {config_path}")
    saved_config = WorldGround3DConfig.from_dict(
        json.loads(config_path.read_text(encoding="utf-8"))
    ).to_dict()
    expected = (
        None
        if expected_config is None
        else WorldGround3DConfig.from_dict(expected_config).to_dict()
    )
    if expected is not None and saved_config != expected:
        raise ValueError(
            "WorldGround3D sidecar config mismatch; fusion, loss, and detection "
            "settings must exactly match the saved sidecar"
        )
    safe_path = root / SIDECAR_SAFE_WEIGHTS_NAME
    bin_path = root / SIDECAR_BIN_WEIGHTS_NAME
    if safe_path.exists() and bin_path.exists():
        raise RuntimeError(
            "ambiguous WorldGround3D sidecar contains both safetensors and bin weights"
        )
    if safe_path.exists():
        from safetensors.torch import load_file

        state = load_file(str(safe_path), device="cpu")
    elif bin_path.exists():
        state = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(
            f"missing {SIDECAR_SAFE_WEIGHTS_NAME} or {SIDECAR_BIN_WEIGHTS_NAME}"
        )
    expected_keys = set(trainable_state_dict(model))
    actual_keys = set(state)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing or unexpected:
        raise RuntimeError(
            "WorldGround3D sidecar state mismatch: "
            f"missing={missing[:12]}, unexpected={unexpected[:12]}"
        )
    incompatible = model.load_state_dict(state, strict=False)
    unexpected_loaded = sorted(incompatible.unexpected_keys)
    missing_trainable = sorted(set(incompatible.missing_keys) & expected_keys)
    if unexpected_loaded or missing_trainable:
        raise RuntimeError(
            "failed to restore WorldGround3D sidecar strictly: "
            f"missing={missing_trainable}, unexpected={unexpected_loaded}"
        )
    return manifest


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return CPU tensors for parameters whose optimizer can update."""

    trainable_names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    state = model.state_dict()
    return {
        name: value.detach().cpu().contiguous()
        for name, value in state.items()
        if name in trainable_names
    }


def _validate_manifest(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    prefix: str = "",
) -> None:
    for key, expected_value in expected.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if key not in actual:
            raise ValueError(f"WorldGround3D sidecar manifest is missing {path}")
        actual_value = actual[key]
        if isinstance(expected_value, Mapping):
            if not isinstance(actual_value, Mapping):
                raise ValueError(f"WorldGround3D manifest field {path} has wrong type")
            _validate_manifest(expected_value, actual_value, prefix=path)
        elif actual_value != expected_value:
            raise ValueError(
                f"WorldGround3D manifest mismatch for {path}: "
                f"expected {expected_value!r}, got {actual_value!r}"
            )


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
