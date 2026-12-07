"""WorldGround3D-Bench registry and data access, organized by HF config.

Every benchmark name, prompt name and path below is the one used by
https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Bench.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
from typing import Iterable

REPO_ID = "VCLab-PolyU/WorldGround3D-Bench"
DEFAULT_ROOT = Path("data/WorldGround3D-Bench")
INTRINSICS = ("provided", "predicted")
# HF split name -> model prompt mode used by the inference code.
PROMPTS = {"text": "category", "bbox": "box", "point": "point"}


@dataclass(frozen=True)
class Benchmark:
    name: str
    prompts: tuple[str, ...]
    standard_prompts: tuple[str, ...]
    sources: tuple[str, ...]
    protocol: str
    metrics: str


BENCHMARKS = {b.name: b for b in (
    Benchmark("worldground3d_bench", ("text",), ("text",), (), "worldground3d",
              "Center-distance AP, ATE, ASE, canonical AOE/ODS (overall, ID, OOD, 4 categories) + ZT@0.35"),
    Benchmark("omni3d", ("text", "bbox", "point"), ("text", "bbox"),
              tuple(f"omni3d_{s}" for s in ("arkitscenes", "hypersim", "kitti", "nuscenes", "objectron", "sunrgbd")),
              "omni3d_wilddet3d_ap", "Oriented 3D IoU AP (overall + 6 subsets)"),
    Benchmark("wilddet3d_bench", ("text", "bbox", "point"), ("text", "bbox"), ("wilddet3d_bench",),
              "wilddet3d_native", "Center-distance AP, AP_r, AP_c, AP_f"),
    Benchmark("av2", ("text", "bbox", "point"), ("text",), ("wilddet3d_argoverse2_ood",),
              "mood_ood", "Center-distance AP, mATE, mASE, canonical mAOE/ODS"),
    Benchmark("scannet", ("text", "bbox", "point"), ("text",), ("wilddet3d_scannet_ood",),
              "mood_ood", "Center-distance AP, mATE, mASE, canonical mAOE/ODS"),
)}
SOURCE_TO_BENCHMARK = {source: b.name for b in BENCHMARKS.values() for source in b.sources}


def get(name: str) -> Benchmark:
    try:
        return BENCHMARKS[name]
    except KeyError:
        raise KeyError(f"unknown benchmark {name!r}; choices={list(BENCHMARKS)}") from None


def standard_suite() -> tuple[tuple[str, str], ...]:
    """The seven-task suite: (benchmark, prompt) pairs."""
    return tuple((b.name, p) for b in BENCHMARKS.values() for p in b.standard_prompts)


def manifest_path(root: str | Path) -> Path:
    return Path(root) / "MANIFEST.json"


def frames_path(root: str | Path, benchmark: str) -> Path:
    return Path(root) / "benchmarks" / get(benchmark).name / "frames.parquet"


def query_shards(root: str | Path, benchmark: str, prompt: str) -> tuple[Path, ...]:
    if prompt not in get(benchmark).prompts:
        raise ValueError(f"{benchmark} supports prompts {get(benchmark).prompts}, got {prompt!r}")
    paths = tuple(sorted((Path(root) / "benchmarks" / benchmark / prompt).glob("*.parquet")))
    if not paths:
        raise FileNotFoundError(f"no {benchmark}/{prompt} Parquet shards under {root}")
    return paths


def annotation_path(root: str | Path, source: str) -> Path:
    return Path(root) / "benchmarks" / SOURCE_TO_BENCHMARK[source] / "official_annotations" / f"{source}.json.gz"


@lru_cache(maxsize=2)
def load_annotations(path: str) -> dict:
    """Official annotations in the legacy scorer representation (WHL dims, local-LHW R_cam)."""
    from .geometry import BOX_CONVENTION, official_annotation_to_scorer
    data = json.loads(gzip.decompress(Path(path).read_bytes()))
    if data.pop("geometry_contract", None) != BOX_CONVENTION:
        raise ValueError(f"expected {BOX_CONVENTION} official annotations: {path}")
    data["annotations"] = [official_annotation_to_scorer(a) for a in data["annotations"]]
    return data


def fingerprint(path: str | Path) -> list[int]:
    """Cheap cache identity: [size, mtime_ns]."""
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def read_parquet(path: str | Path, columns: Iterable[str] | None = None) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=list(columns) if columns else None).to_pylist()


class MediaStore:
    """Read RGB/depth payloads from local ``media/*.tar`` shards via ``media/index.parquet``."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._index = None
        self._handles: OrderedDict = OrderedDict()

    def index(self) -> dict:
        if self._index is None:
            rows = read_parquet(self.root / "media" / "index.parquet")
            self._index = {(row["kind"], row["media_id"]): row for row in rows}
        return self._index

    def get(self, kind: str, media_id: str) -> bytes:
        item = self.index()[(kind, media_id)]
        path = item["tar_path"]
        if path not in self._handles:
            self._handles[path] = (self.root / path).open("rb")
            if len(self._handles) > 8:
                self._handles.popitem(last=False)[1].close()
        self._handles.move_to_end(path)
        handle = self._handles[path]
        handle.seek(item["offset"])
        data = handle.read(item.get("stored_bytes") or item["bytes"])
        if item.get("compression") == "gzip":
            data = gzip.decompress(data)
        if len(data) != item["bytes"]:
            raise ValueError(f"truncated media payload: {path}/{item['member']}")
        return data

    def rgb(self, media_id: str) -> bytes:
        return self.get("rgb", media_id)

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __enter__(self) -> "MediaStore":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def required_media_shards(root: str | Path, benchmarks: Iterable[str], *, depth: bool = False) -> set[str]:
    index = MediaStore(root).index()
    shards = set()
    for name in benchmarks:
        for frame in read_parquet(frames_path(root, name), ("image_id", "depth_id")):
            shards.add(index[("rgb", frame["image_id"])]["tar_path"])
            if depth and frame["depth_id"]:
                shards.add(index[("depth", frame["depth_id"])]["tar_path"])
    return shards


def download(root: str | Path | None = None, benchmarks: Iterable[str] | None = None, *,
             revision: str | None = None, token: str | bool | None = None, depth: bool = False) -> Path:
    """Download the selected benchmarks plus only the media shards they reference."""
    from huggingface_hub import HfApi, snapshot_download
    names = [get(name).name for name in (benchmarks or BENCHMARKS)]
    root = Path(root or os.environ.get("WORLDGROUND3D_BENCH_ROOT") or DEFAULT_ROOT).expanduser().resolve()
    revision = HfApi(token=token).dataset_info(REPO_ID, revision=revision).sha
    common = dict(repo_id=REPO_ID, repo_type="dataset", revision=revision, local_dir=root, token=token)
    snapshot_download(allow_patterns=["MANIFEST.json", "README.md", "EVALUATION.md", "media/index.parquet",
                                      *(f"benchmarks/{name}/*" for name in names)], **common)
    snapshot_download(allow_patterns=sorted(required_media_shards(root, names, depth=depth)), **common)
    (root / "REVISION").write_text(revision + "\n")
    verify(root, names, depth=depth)
    return root


def verify(root: str | Path, benchmarks: Iterable[str] | None = None, *, depth: bool = False) -> dict:
    """Check that every local file the selected benchmarks need has its MANIFEST size."""
    root = Path(root)
    names = [get(name).name for name in (benchmarks or BENCHMARKS)]
    files = {item["path"]: item for item in json.loads(manifest_path(root).read_text())["files"]}
    needed = {path for path in files if path == "media/index.parquet"
              or any(path.startswith(f"benchmarks/{name}/") for name in names)}
    needed |= required_media_shards(root, names, depth=depth)
    for path in sorted(needed):
        item, local = files[path], root / path
        if not local.is_file() or local.stat().st_size != item["size"]:
            raise ValueError(f"missing or truncated: {path}")
    revision = root / "REVISION"
    return {"root": str(root), "benchmarks": names, "files": len(needed),
            "revision": revision.read_text().strip() if revision.is_file() else None}
