"""Exact Omni3D assets and query policy for the unified HF dataset."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, TextIO

from evalkit.omni3d_constants import DATASET_CATEGORIES
from evalkit.wilddet3d import JSON_BY_SUBSET, coco3d_ignore, select_bbox_xywh

from .catalog import DatasetSpec, EvalCatalog
from .parquet import RowLocator, iter_shard_rows


EXPECTED_OMNI3D_QUERIES = 65007
ASSET_SCHEMA = "worldground3d-evalkit-hf-omni3d"
METADATA_COLUMNS = (
    "source_image_id",
    "source_image_json",
    "width",
    "height",
    "intrinsics_3x3",
    "objects",
)


def raw_image(row: Mapping[str, Any]) -> dict[str, Any]:
    value = json.loads(str(row["source_image_json"]))
    if str(value.get("id")) != str(row["source_image_id"]):
        raise ValueError("source_image_json ID does not match source_image_id")
    return value


def raw_annotations(row: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    values = []
    for obj in row.get("objects") or ():
        annotation = json.loads(str(obj["raw_json"]))
        if str(annotation.get("image_id")) != str(row["source_image_id"]):
            raise ValueError("object raw_json image_id does not match its image row")
        values.append(annotation)
    return tuple(values)


def query_categories(
    row: Mapping[str, Any], *, subset: str
) -> tuple[str, ...]:
    """Return WildDet3D present categories with at least one non-ignored GT."""

    allowed = set(DATASET_CATEGORIES[subset])
    height = int(row["height"])
    categories: set[str] = set()
    for annotation in raw_annotations(row):
        category = str(annotation.get("category_name") or "")
        if category not in allowed:
            continue
        bbox = select_bbox_xywh(annotation)
        if bbox is None:
            continue
        if coco3d_ignore(
            annotation,
            bbox,
            image_height=height,
            truncation_thres=0.33333333,
            visibility_thres=0.33333333,
            min_height_thres=0.0625,
            max_height_thres=1.50,
            max_depth=1e8,
        ):
            continue
        categories.add(category)
    return tuple(sorted(categories))


def build_omni3d_assets(
    hf_root: str | Path,
    out_root: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    catalog = EvalCatalog.load(hf_root)
    specs = catalog.specs(protocol="omni3d_wilddet3d_ap")
    output = Path(out_root).expanduser().resolve()
    json_root = output / "omni3d_json"
    manifest_root = output / "manifest"
    json_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)

    subsets: dict[str, Any] = {}
    for spec in specs:
        destination = json_root / JSON_BY_SUBSET[spec.subset]
        _write_official_json(spec, destination, overwrite=overwrite)
        subsets[spec.subset] = {
            "config_name": spec.config_name,
            "rows": spec.rows,
            "objects": spec.objects,
            "json": str(destination),
        }

    queries_path = manifest_root / "queries.jsonl"
    query_count = _write_queries(specs, queries_path, overwrite=overwrite)
    if query_count != EXPECTED_OMNI3D_QUERIES:
        raise ValueError(
            f"Omni3D query policy mismatch: {query_count} != "
            f"{EXPECTED_OMNI3D_QUERIES}"
        )
    summary = {
        "schema": ASSET_SCHEMA,
        "hf_root": str(catalog.root),
        "json_root": str(json_root),
        "queries": str(queries_path),
        "query_count": query_count,
        "subsets": subsets,
    }
    _atomic_json(output / "summary.json", summary)
    return summary


def _write_official_json(
    spec: DatasetSpec, destination: Path, *, overwrite: bool
) -> None:
    if destination.exists() and not overwrite:
        raise FileExistsError(f"output exists; pass --overwrite: {destination}")
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write('{"images":[')
            _write_field_stream(handle, _iter_images(spec))
            handle.write('],"annotations":[')
            _write_field_stream(handle, _iter_annotations(spec))
            handle.write('],"categories":')
            json.dump(
                list(spec.categories),
                handle,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            handle.write(",\"info\":")
            json.dump(
                spec.metadata.get("source_info") or {},
                handle,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            handle.write("}\n")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _iter_spec_rows(spec: DatasetSpec) -> Iterable[tuple[RowLocator, dict[str, Any]]]:
    for shard_index, path in enumerate(spec.shards):
        yield from iter_shard_rows(
            spec,
            shard_index,
            path,
            columns=METADATA_COLUMNS,
        )


def _iter_images(spec: DatasetSpec) -> Iterable[dict[str, Any]]:
    observed = 0
    for _locator, row in _iter_spec_rows(spec):
        yield raw_image(row)
        observed += 1
    if observed != spec.rows:
        raise ValueError(f"{spec.config_name}: image count {observed} != {spec.rows}")


def _iter_annotations(spec: DatasetSpec) -> Iterable[dict[str, Any]]:
    observed = 0
    for _locator, row in _iter_spec_rows(spec):
        for annotation in raw_annotations(row):
            yield annotation
            observed += 1
    if observed != spec.objects:
        raise ValueError(
            f"{spec.config_name}: annotation count {observed} != {spec.objects}"
        )


def _write_queries(
    specs: tuple[DatasetSpec, ...], destination: Path, *, overwrite: bool
) -> int:
    if destination.exists() and not overwrite:
        raise FileExistsError(f"output exists; pass --overwrite: {destination}")
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    count = 0
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for spec in specs:
                for locator, row in _iter_spec_rows(spec):
                    for category in query_categories(row, subset=spec.subset):
                        record = {
                            "index": count,
                            "config_name": spec.config_name,
                            "sub_dataset": spec.subset,
                            "image_id": str(row["source_image_id"]),
                            "category": category,
                            "width": int(row["width"]),
                            "height": int(row["height"]),
                            "K": _matrix3x3(row["intrinsics_3x3"]),
                            "shard_index": locator.shard_index,
                            "row_index": locator.row_index,
                        }
                        handle.write(
                            json.dumps(
                                record,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                        count += 1
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return count


def _write_field_stream(handle: TextIO, values: Iterable[Mapping[str, Any]]) -> None:
    first = True
    for value in values:
        if not first:
            handle.write(",")
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        first = False


def _matrix3x3(values: Any) -> list[list[float]]:
    flat = [float(value) for value in values]
    if len(flat) != 9:
        raise ValueError("intrinsics_3x3 must contain nine values")
    return [flat[0:3], flat[3:6], flat[6:9]]


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)
