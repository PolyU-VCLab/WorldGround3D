"""Per-source view of the detection benchmarks in a local WorldGround3D-Bench checkout."""

from __future__ import annotations

from collections import defaultdict
from functools import cached_property, lru_cache
import math
from pathlib import Path
from typing import Any

from .benchmarks import (BENCHMARKS, SOURCE_TO_BENCHMARK, annotation_path, frames_path, get,
                         load_annotations, manifest_path, read_parquet)

FRAMES_PER_SHARD = 256


@lru_cache(maxsize=5)
def _frames(path: str) -> tuple[dict, ...]:
    return tuple(read_parquet(path))


class DatasetSpec:
    """One official source (e.g. ``omni3d_kitti``); work is split into fixed frame shards."""

    def __init__(self, root: Path, config_name: str) -> None:
        self.root = root
        self.config_name = config_name
        self.dataset_family = SOURCE_TO_BENCHMARK[config_name]
        self.subset = config_name.removeprefix("omni3d_") if self.dataset_family == "omni3d" else config_name
        self.split = "test"
        self.protocol = get(self.dataset_family).protocol
        self.frames_path = frames_path(root, self.dataset_family)
        self.annotation_path = annotation_path(root, config_name)

    @property
    def is_omni3d(self) -> bool:
        return self.protocol == "omni3d_wilddet3d_ap"

    @cached_property
    def frames(self) -> tuple[dict, ...]:
        return tuple(r for r in _frames(str(self.frames_path)) if r["source_config"] == self.config_name)

    @property
    def rows(self) -> int:
        return len(self.frames)

    @cached_property
    def shards(self) -> tuple[Path, ...]:
        return (self.frames_path,) * math.ceil(self.rows / FRAMES_PER_SHARD)

    def shard_frames(self, shard_index: int) -> tuple[dict, ...]:
        return self.frames[shard_index * FRAMES_PER_SHARD:(shard_index + 1) * FRAMES_PER_SHARD]

    @property
    def annotations(self) -> dict:
        return load_annotations(str(self.annotation_path))

    @cached_property
    def annotation_index(self) -> tuple[dict, dict]:
        images = {str(image["id"]): image for image in self.annotations["images"]}
        by_image = defaultdict(list)
        for annotation in self.annotations["annotations"]:
            by_image[str(annotation["image_id"])].append(annotation)
        return images, by_image

    @property
    def categories(self) -> tuple[dict[str, Any], ...]:
        return tuple(self.annotations["categories"])

    @property
    def objects(self) -> int:
        return len(self.annotations["annotations"])

    @property
    def valid_3d_objects(self) -> int:
        return sum(bool(a.get("valid3D", True)) for a in self.annotations["annotations"])

    @cached_property
    def metadata(self) -> dict[str, Any]:
        return {"annotation_filename": f"{self.config_name}.json",
                "source_info": self.annotations.get("info") or {}}


class EvalCatalog:
    """Detection sources whose benchmark folder is present under ``root``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.manifest_path = manifest_path(root)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"not a WorldGround3D-Bench checkout (missing MANIFEST.json): {root}")
        self._specs = {source: DatasetSpec(root, source)
                       for benchmark in BENCHMARKS.values() for source in benchmark.sources
                       if frames_path(root, benchmark.name).is_file()}

    @classmethod
    def load(cls, root: str | Path) -> "EvalCatalog":
        return cls(Path(root).expanduser().resolve())

    def get(self, config_name: str) -> DatasetSpec:
        try:
            return self._specs[config_name]
        except KeyError:
            raise KeyError(f"unknown or missing source {config_name!r}; available={list(self.names())}") from None

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs))

    def specs(self, *, protocol: str | None = None) -> tuple[DatasetSpec, ...]:
        values = tuple(self._specs[name] for name in self.names())
        return values if protocol is None else tuple(s for s in values if s.protocol == protocol)

    def as_dict(self) -> dict[str, Any]:
        revision = self.root / "REVISION"
        return {"root": str(self.root),
                "revision": revision.read_text().strip() if revision.is_file() else None,
                "sources": [{"source": s.config_name, "benchmark": s.dataset_family, "subset": s.subset,
                             "frames": s.rows, "objects": s.objects, "valid_3d_objects": s.valid_3d_objects,
                             "shards": len(s.shards), "protocol": s.protocol} for s in self.specs()]}
