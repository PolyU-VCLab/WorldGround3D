"""Shard-aware row streaming for the detection benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import io
import json
from pathlib import Path
from typing import Any, Iterator, Sequence

from .benchmarks import MediaStore
from .catalog import DatasetSpec


@dataclass(frozen=True)
class RowLocator:
    config_name: str
    shard_index: int
    row_index: int
    path: Path


@lru_cache(maxsize=1)
def _media(root: Path) -> MediaStore:
    return MediaStore(root)


def assigned_shards(
    specs: Sequence[DatasetSpec], *, rank: int, world_size: int
) -> tuple[tuple[DatasetSpec, int, Path], ...]:
    if world_size <= 0 or rank < 0 or rank >= world_size:
        raise ValueError(f"invalid distributed coordinates rank={rank}, world={world_size}")
    flattened = [
        (spec, shard_index, path)
        for spec in specs
        for shard_index, path in enumerate(spec.shards)
    ]
    return tuple(item for index, item in enumerate(flattened) if index % world_size == rank)


def iter_shard_rows(
    spec: DatasetSpec,
    shard_index: int,
    path: Path,
    *,
    columns: Sequence[str],
    batch_size: int = 32,
    max_rows: int = 0,
) -> Iterator[tuple[RowLocator, dict[str, Any]]]:
    """Frame rows joined with the official image/annotation JSON and, if requested, RGB bytes."""
    images, by_image = spec.annotation_index if {"source_image_json", "objects"} & set(columns) else ({}, {})
    for index, frame in enumerate(spec.shard_frames(shard_index)):
        if max_rows and index >= max_rows:
            return
        key = str(frame["source_image_id"])
        row = {name: frame[name] for name in columns if name in frame}
        if "image" in columns:
            row["image"] = {"bytes": _media(spec.root).rgb(frame["image_id"]), "path": None}
        if "source_image_json" in columns:
            row["source_image_json"] = json.dumps(images[key], ensure_ascii=False)
        if "objects" in columns:
            row["objects"] = [{"raw_json": json.dumps(a, ensure_ascii=False)} for a in by_image.get(key, ())]
        missing = set(columns) - row.keys()
        if missing:
            raise ValueError(f"unsupported columns {sorted(missing)}")
        yield RowLocator(spec.config_name, shard_index, index, path), row


def decode_rgb_bytes(value: Any) -> Any:
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("evalkit RGB decoding requires Pillow") from error
    if not isinstance(value, dict) or value.get("bytes") is None:
        raise ValueError("RGB cell does not contain embedded bytes")
    image = Image.open(io.BytesIO(value["bytes"]))
    image.load()
    return image.convert("RGB")
