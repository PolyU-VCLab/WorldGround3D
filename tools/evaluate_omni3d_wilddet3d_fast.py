#!/usr/bin/env python
"""Fast WildDet3D-style Omni3D metric evaluation for saved predictions.

This is the high-throughput metric-only path. It intentionally avoids building
millions of Python detection dictionaries and does not write expanded detection
JSONL by default.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

try:
    import orjson
except Exception:  # pragma: no cover
    orjson = None

try:
    from numba import njit
except Exception:  # pragma: no cover
    njit = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evalkit.wilddet3d import (  # noqa: E402
    EVAL_PROX_SUBSETS,
    JSON_BY_SUBSET,
    MAX_DETS,
    MetricAccumulator,
    EvalParams,
    OMNI3D_IN,
    OMNI3D_OUT,
    filter_wilddet3d_datasets,
    load_wilddet3d_datasets,
    mean_named_categories,
    normalize_subset,
    rotation_angle,
    canonicalize_rotation,
)
from vlmdet3d_vl.model.worldground3d.evaluation import (  # noqa: E402
    evaluate_targetness_records,
    label_targetness_record_from_geometry,
)
from vlmdet3d_vl.model.worldground3d.geometry.box_coder import (  # noqa: E402
    rotation_matrix_to_sincos_01,
)


DEFAULT_OMNI3D_JSON_ROOT = os.environ.get("OMNI3D_JSON_ROOT")
DEFAULT_SUBSETS = tuple(JSON_BY_SUBSET.keys())


@dataclass
class GTGroup:
    ids: np.ndarray
    bbox: np.ndarray
    area: np.ndarray
    center: np.ndarray
    dims: np.ndarray
    rot: np.ndarray
    corners: np.ndarray
    depth: np.ndarray
    ignore2d: np.ndarray
    ignore3d: np.ndarray


@dataclass
class PredGroup:
    scores: np.ndarray
    scores3d: np.ndarray
    bbox: np.ndarray
    area: np.ndarray
    center: np.ndarray
    dims: np.ndarray
    rot_sincos: np.ndarray
    depth: np.ndarray


@dataclass
class ImageEvalCache:
    pred: PredGroup | None
    gt: GTGroup | None
    dt_scores: np.ndarray
    ious: np.ndarray
    proximity: np.ndarray | None


_BOX3D_OVERLAP = None
_TRIANGLE_INDEX_CACHE: dict[torch.device, torch.Tensor] = {}


if njit is not None:

    @njit(cache=False)  # Import aliases in smoke tests must not leak into CLI workers.
    def _match_detections_numba(
        ious: np.ndarray,
        gt_ignore: np.ndarray,
        proximity: np.ndarray,
        has_proximity: bool,
        thresholds: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_count = thresholds.shape[0]
        d_count = ious.shape[0]
        g_count = ious.shape[1]
        matches = np.full((t_count, d_count), -1, dtype=np.int64)
        gt_matches = np.zeros((t_count, g_count), dtype=np.int64)
        dt_ignore = np.zeros((t_count, d_count), dtype=np.bool_)
        for tind in range(t_count):
            threshold = thresholds[tind]
            for dind in range(d_count):
                best = threshold
                if best > 1.0 - 1e-10:
                    best = 1.0 - 1e-10
                match = -1
                for gind in range(g_count):
                    if has_proximity and not proximity[dind, gind]:
                        continue
                    if gt_matches[tind, gind] > 0:
                        continue
                    if match > -1 and (not gt_ignore[match]) and gt_ignore[gind]:
                        break
                    if ious[dind, gind] < best:
                        continue
                    best = ious[dind, gind]
                    match = gind
                if match >= 0:
                    matches[tind, dind] = match
                    dt_ignore[tind, dind] = gt_ignore[match]
                    gt_matches[tind, match] = dind + 1
        return matches, gt_matches, dt_ignore

else:
    _match_detections_numba = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument(
        "--json-root",
        default=DEFAULT_OMNI3D_JSON_ROOT,
        required=DEFAULT_OMNI3D_JSON_ROOT is None,
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--subsets", nargs="+", default=list(DEFAULT_SUBSETS), choices=list(DEFAULT_SUBSETS))
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--metric-device", default=None)
    parser.add_argument("--eval-scope", choices=("full", "predictions"), default="full")
    parser.add_argument("--per-class", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--progress-every", type=int, default=5000)
    parser.add_argument("--parallel-workers", type=int, default=0)
    parser.add_argument("--parallel-devices", default=None, help="Comma-separated devices for parallel workers, e.g. cuda:0,cuda:1")
    parser.add_argument(
        "--targetness-match-iou",
        type=float,
        default=0.5,
        help="2D IoU threshold for Hungarian query/GT targetness labels.",
    )
    parser.add_argument(
        "--oracle-components",
        nargs="*",
        choices=("depth", "dimensions", "rotation"),
        default=(),
        help=(
            "Diagnostic only: replace matched predictions' selected 3D "
            "components with GT before metric evaluation. Matching is fixed "
            "by score-ordered 2D IoU and is identical across oracle modes."
        ),
    )
    parser.add_argument(
        "--oracle-match-iou",
        type=float,
        default=0.3,
        help="Minimum 2D IoU for the fixed score-ordered oracle association.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print(f"[fast] load datasets json_root={args.json_root}", flush=True)
    datasets = load_wilddet3d_datasets(json_root=args.json_root, subsets=args.subsets)

    print(f"[fast] parse predictions {args.predictions}", flush=True)
    pred_groups, image_ids_by_subset, n_records, n_detections = parse_prediction_groups(
        Path(args.predictions),
        datasets=datasets,
        top_k=args.top_k,
        progress_every=args.progress_every,
    )
    if args.eval_scope == "predictions":
        datasets = filter_wilddet3d_datasets(datasets, image_ids_by_subset)

    gt_groups_by_subset = {subset: build_gt_groups(dataset) for subset, dataset in datasets.items()}
    oracle_components = tuple(dict.fromkeys(args.oracle_components))
    oracle_stats = None
    if oracle_components:
        if not 0.0 <= float(args.oracle_match_iou) <= 1.0:
            raise ValueError("--oracle-match-iou must be in [0,1]")
        oracle_stats = apply_geometry_oracle(
            pred_groups,
            gt_groups_by_subset,
            components=oracle_components,
            match_iou_threshold=float(args.oracle_match_iou),
        )
        print(f"[fast] geometry oracle {json.dumps(oracle_stats, sort_keys=True)}", flush=True)
    parallel_workers = int(args.parallel_workers or 0)
    parallel_devices = parse_parallel_devices(args.parallel_devices, parallel_workers)
    if parallel_workers > 1:
        metric_device = None
        print(f"[fast] evaluate backend=wilddet3d_vis4d parallel_workers={parallel_workers} devices={parallel_devices}", flush=True)
        metrics = evaluate_fast_parallel(
            datasets=datasets,
            gt_groups_by_subset=gt_groups_by_subset,
            pred_groups=pred_groups,
            devices=parallel_devices,
            per_class=args.per_class,
            out_dir=out_dir,
        )
    else:
        metric_device = args.metric_device or "cpu"
        print(f"[fast] evaluate backend=wilddet3d_vis4d device={metric_device}", flush=True)
        metrics = evaluate_fast(
            datasets=datasets,
            gt_groups_by_subset=gt_groups_by_subset,
            pred_groups=pred_groups,
            metric_device=metric_device,
            per_class=args.per_class,
        )
    metrics["n_detections"] = n_detections
    metrics["iou_backend"] = "wilddet3d_vis4d"
    metrics["rotation_sincos_projection"] = "pairwise_unit_circle"
    metrics["rotation_projection_eps"] = 1e-6
    targetness_metrics = evaluate_targetness_records(
        iter_geometry_labeled_targetness_records(
            Path(args.predictions),
            datasets=datasets,
            gt_groups_by_subset=gt_groups_by_subset,
            match_iou_threshold=args.targetness_match_iou,
        )
    )
    metrics["targetness"] = targetness_metrics
    write_json(out_dir / "wilddet3d_metrics.json", metrics)

    summary = {
        "input_format": "raw_json_raw_images",
        "metric_style": "WildDet3D Omni3D fast",
        "eval_scope": args.eval_scope,
        "predictions": str(args.predictions),
        "json_root": str(args.json_root),
        "subsets": list(args.subsets),
        "top_k": args.top_k,
        "wilddet3d_max_dets": list(MAX_DETS),
        "iou_backend": "wilddet3d_vis4d",
        "rotation_sincos_projection": "pairwise_unit_circle",
        "rotation_projection_eps": 1e-6,
        "metric_device": metric_device,
        "parallel_workers": parallel_workers,
        "parallel_devices": parallel_devices,
        "n_query_records": n_records,
        "n_detections": n_detections,
        "dataset_image_counts": {subset: len(dataset.images) for subset, dataset in datasets.items()},
        "metrics_3d_overall": metrics.get("overall", {}).get("3D", {}).get("metrics", {}),
        "metrics_2d_overall": metrics.get("overall", {}).get("2D", {}).get("metrics", {}),
        "targetness_metrics": targetness_metrics,
        "oracle_components": list(oracle_components),
        "oracle_match_iou": float(args.oracle_match_iou) if oracle_components else None,
        "oracle_stats": oracle_stats,
        "total_seconds": time.perf_counter() - t0,
        "outputs": {
            "metrics": str(out_dir / "wilddet3d_metrics.json"),
            "run_summary": str(out_dir / "run_summary.json"),
        },
    }
    write_json(out_dir / "run_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True), flush=True)


def iter_geometry_labeled_targetness_records(
    path: Path,
    *,
    datasets: Mapping[str, Any],
    gt_groups_by_subset: Mapping[str, Mapping[tuple[str, str], GTGroup]],
    match_iou_threshold: float,
) -> Iterable[dict[str, Any]]:
    """Stream records with GT-derived labels for binary targetness metrics."""

    loads = orjson.loads if orjson is not None else json.loads
    with path.open("rb") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = loads(line)
            subset = normalize_subset(
                record.get("sub_dataset")
                or record.get("subset")
                or record.get("dataset_name")
            )
            image_id = str(
                record.get("image_id")
                if record.get("image_id") is not None
                else record.get("frame_id")
            )
            category = str(record.get("category") or record.get("query_category"))
            dataset = datasets.get(subset)
            if dataset is None or image_id not in dataset.images:
                # Preserve explicit labels for non-official/custom records, but
                # never invent GT presence without an image lookup.
                yield dict(record)
                continue
            present = category in set(
                dataset.query_categories_by_image.get(image_id, ())
            )
            group = gt_groups_by_subset.get(subset, {}).get((image_id, category))
            if group is None:
                boxes_xyxy = np.empty((0, 4), dtype=np.float64)
                ignored_boxes_xyxy = np.empty((0, 4), dtype=np.float64)
            else:
                ignore = np.asarray(group.ignore2d, dtype=bool)
                boxes_xyxy = np.asarray(group.bbox, dtype=np.float64)[~ignore].copy()
                ignored_boxes_xyxy = np.asarray(group.bbox, dtype=np.float64)[ignore].copy()
                if boxes_xyxy.size:
                    boxes_xyxy[:, 2:] += boxes_xyxy[:, :2]
                if ignored_boxes_xyxy.size:
                    ignored_boxes_xyxy[:, 2:] += ignored_boxes_xyxy[:, :2]
            yield label_targetness_record_from_geometry(
                record,
                category_present=present,
                gt_boxes_xyxy=boxes_xyxy,
                ignored_gt_boxes_xyxy=ignored_boxes_xyxy,
                match_iou_threshold=match_iou_threshold,
            )


def parse_prediction_groups(
    path: Path,
    *,
    datasets: Mapping[str, Any],
    top_k: int,
    progress_every: int,
) -> tuple[dict[str, dict[str, dict[str, PredGroup]]], dict[str, set[str]], int, int]:
    out: dict[str, dict[str, dict[str, PredGroup]]] = defaultdict(lambda: defaultdict(dict))
    image_ids_by_subset: dict[str, set[str]] = defaultdict(set)
    n_records = 0
    n_detections = 0
    loads = orjson.loads if orjson is not None else json.loads

    with path.open("rb") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = loads(line)
            except Exception as error:
                raise ValueError(
                    f"prediction line {line_number} field <json>: invalid JSON"
                ) from error
            if not isinstance(record, Mapping):
                raise ValueError(
                    f"prediction line {line_number} field <record>: "
                    f"expected an object, got {type(record).__name__}"
                )
            n_records += 1
            subset_field, subset_value = _first_schema_field(
                record,
                ("sub_dataset", "subset", "dataset_name"),
            )
            subset = normalize_subset(subset_value)
            if not subset:
                raise ValueError(
                    f"prediction line {line_number} field {subset_field}: "
                    "subset must be non-empty"
                )
            dataset = datasets.get(subset)
            if dataset is None:
                raise ValueError(
                    f"prediction line {line_number} field {subset_field}: "
                    f"unknown or unloaded subset {subset!r}; "
                    f"loaded subsets={sorted(datasets)}"
                )

            image_field, image_value = _first_schema_field(
                record,
                ("image_id", "frame_id"),
            )
            image_id = "" if image_value is None else str(image_value).strip()
            if not image_id:
                raise ValueError(
                    f"prediction line {line_number} field {image_field}: "
                    "image ID must be non-empty"
                )
            if image_id not in dataset.images:
                raise ValueError(
                    f"prediction line {line_number} field {image_field}: "
                    f"image ID {image_id!r} is not present in subset {subset!r}"
                )

            category_field, category_value = _first_schema_field(
                record,
                ("category", "query_category"),
            )
            category = "" if category_value is None else str(category_value).strip()
            allowed_categories = set(dataset.categories)
            if category not in allowed_categories:
                raise ValueError(
                    f"prediction line {line_number} field {category_field}: "
                    f"category {category!r} is not evaluated by subset {subset!r}"
                )
            image_ids_by_subset[subset].add(image_id)
            preds = record.get("geometry_predictions", [])
            if isinstance(preds, (str, bytes, Mapping)) or not isinstance(
                preds, Sequence
            ):
                raise ValueError(
                    f"prediction line {line_number} field geometry_predictions: "
                    "expected a list"
                )
            if preds:
                preds_by_category: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
                for pred_index, pred in enumerate(preds):
                    pred_field = f"geometry_predictions[{pred_index}]"
                    if not isinstance(pred, Mapping):
                        raise ValueError(
                            f"prediction line {line_number} field {pred_field}: "
                            f"expected an object, got {type(pred).__name__}"
                        )
                    pred_value = pred.get("category", category)
                    pred_category = (
                        "" if pred_value is None else str(pred_value).strip()
                    )
                    if pred_category not in allowed_categories:
                        raise ValueError(
                            f"prediction line {line_number} field "
                            f"{pred_field}.category: category {pred_category!r} "
                            f"is not evaluated by subset {subset!r}"
                        )
                    preds_by_category[pred_category].append(pred)
                for pred_category, pred_rows in preds_by_category.items():
                    new_group = preds_to_group(pred_rows, top_k=top_k)
                    existing = out[subset][pred_category].get(image_id)
                    out[subset][pred_category][image_id] = new_group if existing is None else merge_pred_groups(existing, new_group, top_k=top_k)
                    n_detections += len(new_group.scores)
            if progress_every and n_records % progress_every == 0:
                print(f"[fast] parsed records={n_records} detections={n_detections}", flush=True)

    return out, image_ids_by_subset, n_records, n_detections


def _first_schema_field(
    record: Mapping[str, Any],
    names: Sequence[str],
) -> tuple[str, Any]:
    """Return the first explicitly supplied schema alias and its value."""

    for name in names:
        if name in record:
            return name, record[name]
    return "|".join(names), None


def preds_to_group(preds: Sequence[Mapping[str, Any]], *, top_k: int) -> PredGroup:
    scores = np.asarray([float(pred["score"]) for pred in preds], dtype=np.float64)
    scores3d = np.asarray(
        [float(pred.get("score3d", pred["score"])) for pred in preds],
        dtype=np.float64,
    )
    bbox = np.asarray([prediction_bbox_xywh(pred) for pred in preds], dtype=np.float64)
    center = np.asarray([finite(pred.get("center_cam"), 3) for pred in preds], dtype=np.float64)
    dims = np.asarray([finite(pred.get("dimensions"), 3) for pred in preds], dtype=np.float64)
    rot = np.asarray([finite(pred.get("rotation_sincos"), 6, default=0.5) for pred in preds], dtype=np.float64)
    return arrays_to_group(scores=scores, scores3d=scores3d, bbox=bbox, center=center, dims=dims, rot_sincos=rot, top_k=top_k)


def arrays_to_group(
    *,
    scores: np.ndarray,
    scores3d: np.ndarray,
    bbox: np.ndarray,
    center: np.ndarray,
    dims: np.ndarray,
    rot_sincos: np.ndarray,
    top_k: int,
) -> PredGroup:
    order2d = np.argsort(-scores, kind="mergesort")[:top_k]
    order3d = np.argsort(-scores3d, kind="mergesort")[:top_k]
    # Inference stores the union too, but merging repeated image/category
    # records can introduce more candidates. Retain each mode's independent
    # top-k before metric preparation.
    order = np.asarray(
        list(dict.fromkeys(np.concatenate([order2d, order3d]).tolist())),
        dtype=np.int64,
    )
    scores = scores[order]
    scores3d = scores3d[order]
    bbox = bbox[order]
    center = center[order]
    dims = dims[order]
    rot = rot_sincos[order]
    area = np.maximum(bbox[:, 2], 0.0) * np.maximum(bbox[:, 3], 0.0)
    depth = center[:, 2].astype(np.float64)
    return PredGroup(scores=scores, scores3d=scores3d, bbox=bbox, area=area, center=center, dims=dims, rot_sincos=rot, depth=depth)


def merge_pred_groups(left: PredGroup, right: PredGroup, *, top_k: int) -> PredGroup:
    return arrays_to_group(
        scores=np.concatenate([left.scores, right.scores]),
        scores3d=np.concatenate([left.scores3d, right.scores3d]),
        bbox=np.concatenate([left.bbox, right.bbox], axis=0),
        center=np.concatenate([left.center, right.center], axis=0),
        dims=np.concatenate([left.dims, right.dims], axis=0),
        rot_sincos=np.concatenate([left.rot_sincos, right.rot_sincos], axis=0),
        top_k=top_k,
    )


def build_gt_groups(dataset: Any) -> dict[tuple[str, str], GTGroup]:
    out = {}
    for key, rows in dataset.gts_by_img_cat.items():
        out[key] = GTGroup(
            ids=np.asarray([int(row["id"]) for row in rows], dtype=np.int64),
            bbox=np.asarray([row["bbox"] for row in rows], dtype=np.float64),
            area=np.asarray([float(row["area"]) for row in rows], dtype=np.float64),
            center=np.asarray([row["center_cam"] for row in rows], dtype=np.float64),
            dims=np.asarray([row["dimensions"] for row in rows], dtype=np.float64),
            rot=np.asarray([row["R_cam"] for row in rows], dtype=np.float64),
            corners=np.asarray([row["bbox3D"] for row in rows], dtype=np.float64),
            depth=np.asarray([float(row["depth"]) for row in rows], dtype=np.float64),
            ignore2d=np.asarray([bool(row["ignore2D"]) for row in rows], dtype=bool),
            ignore3d=np.asarray([bool(row["ignore3D"]) for row in rows], dtype=bool),
        )
    return out


def apply_geometry_oracle(
    pred_groups: Mapping[str, Mapping[str, Mapping[str, PredGroup]]],
    gt_groups_by_subset: Mapping[str, Mapping[tuple[str, str], GTGroup]],
    *,
    components: Sequence[str],
    match_iou_threshold: float,
) -> dict[str, Any]:

    selected = frozenset(str(item) for item in components)
    unsupported = selected - {"depth", "dimensions", "rotation"}
    if unsupported:
        raise ValueError(f"unsupported oracle components: {sorted(unsupported)}")

    matched = 0
    candidate_gt = 0
    groups_with_matches = 0
    matched_ious: list[float] = []
    for subset, by_category in pred_groups.items():
        gt_groups = gt_groups_by_subset.get(subset, {})
        for category, by_image in by_category.items():
            for image_id, pred in list(by_image.items()):
                gt = gt_groups.get((str(image_id), str(category)))
                if gt is None or not len(pred.scores) or not len(gt.ids):
                    continue
                valid_gt = np.flatnonzero(~np.asarray(gt.ignore3d, dtype=bool))
                candidate_gt += int(valid_gt.size)
                if not valid_gt.size:
                    continue
                overlaps = iou2d_numpy(pred.bbox, gt.bbox[valid_gt])
                available = np.ones(valid_gt.size, dtype=bool)
                associations: list[tuple[int, int, float]] = []
                for pred_index in np.argsort(-pred.scores3d, kind="mergesort"):
                    possible = np.flatnonzero(available)
                    if not possible.size:
                        break
                    local = int(possible[np.argmax(overlaps[pred_index, possible])])
                    overlap = float(overlaps[pred_index, local])
                    if overlap < float(match_iou_threshold):
                        continue
                    available[local] = False
                    associations.append((int(pred_index), int(valid_gt[local]), overlap))
                if not associations:
                    continue

                center = pred.center.copy()
                dims = pred.dims.copy()
                rot = pred.rot_sincos.copy()
                if "rotation" in selected:
                    gt_rot_sincos = rotation_matrix_to_sincos_01(
                        torch.as_tensor(gt.rot, dtype=torch.float32)
                    ).cpu().numpy().astype(np.float64)
                for pred_index, gt_index, overlap in associations:
                    if "depth" in selected:
                        pred_depth = float(center[pred_index, 2])
                        gt_depth = float(gt.center[gt_index, 2])
                        if pred_depth > 1e-8 and math.isfinite(pred_depth):
                            center[pred_index] *= gt_depth / pred_depth
                        else:
                            center[pred_index, 2] = gt_depth
                    if "dimensions" in selected:
                        dims[pred_index] = gt.dims[gt_index]
                    if "rotation" in selected:
                        rot[pred_index] = gt_rot_sincos[gt_index]
                    matched_ious.append(overlap)
                matched += len(associations)
                groups_with_matches += 1
                by_image[image_id] = PredGroup(
                    scores=pred.scores,
                    scores3d=pred.scores3d,
                    bbox=pred.bbox,
                    area=pred.area,
                    center=center,
                    dims=dims,
                    rot_sincos=rot,
                    depth=center[:, 2].astype(np.float64),
                )

    return {
        "components": sorted(selected),
        "match_iou_threshold": float(match_iou_threshold),
        "matched_predictions": int(matched),
        "candidate_valid_gt": int(candidate_gt),
        "groups_with_matches": int(groups_with_matches),
        "mean_matched_2d_iou": (
            float(np.mean(matched_ious)) if matched_ious else None
        ),
    }


def parse_parallel_devices(value: str | None, workers: int) -> list[str]:
    if workers <= 1:
        return []
    if value:
        devices = [item.strip() for item in value.split(",") if item.strip()]
    else:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible:
            raw = [item.strip() for item in visible.split(",") if item.strip()]
            devices = [f"cuda:{idx}" for idx in range(len(raw))]
        else:
            devices = [f"cuda:{idx}" for idx in range(workers)]
    if not devices:
        devices = ["cpu"]
    return [devices[idx % len(devices)] for idx in range(workers)]


def evaluate_fast_parallel(
    *,
    datasets: Mapping[str, Any],
    gt_groups_by_subset: Mapping[str, Mapping[tuple[str, str], GTGroup]],
    pred_groups: Mapping[str, Mapping[str, Mapping[str, PredGroup]]],
    devices: Sequence[str],
    per_class: bool,
    out_dir: Path,
) -> dict[str, Any]:
    tasks = build_parallel_category_tasks(datasets=datasets, gt_groups_by_subset=gt_groups_by_subset, pred_groups=pred_groups, n_workers=len(devices))
    row_dir = out_dir / "_parallel_rows"
    overall_row_dir = out_dir / "_parallel_overall_rows"
    row_dir.mkdir(parents=True, exist_ok=True)
    overall_row_dir.mkdir(parents=True, exist_ok=True)

    globals_payload = {
        "datasets": datasets,
        "gt_groups_by_subset": gt_groups_by_subset,
        "pred_groups": pred_groups,
    }
    worker_args = [
        {
            "worker_idx": idx,
            "device": devices[idx],
            "tasks": worker_tasks,
            "row_path": str(row_dir / f"worker_{idx:03d}.pkl"),
        }
        for idx, worker_tasks in enumerate(tasks)
    ]
    worker_args = [item for item in worker_args if item["tasks"]]
    if not worker_args:
        return evaluate_fast(
            datasets=datasets,
            gt_groups_by_subset=gt_groups_by_subset,
            pred_groups=pred_groups,
            metric_device=devices[0] if devices else None,
            per_class=per_class,
        )

    ctx = mp.get_context("fork")
    with ctx.Pool(processes=len(worker_args), initializer=_parallel_worker_init, initargs=(globals_payload,)) as pool:
        stats = pool.map(_parallel_category_worker, worker_args)
    for item in stats:
        print(
            f"[fast][parallel] worker={item['worker_idx']} device={item['device']} "
            f"categories={item['n_categories']} rows={item['n_rows']} seconds={item['seconds']:.2f}",
            flush=True,
        )

    overall_categories = sorted({cat for dataset in datasets.values() for cat in dataset.categories})
    overall_acc = {"2D": MetricAccumulator(EvalParams("2D"), overall_categories), "3D": MetricAccumulator(EvalParams("3D"), overall_categories)}
    overall_cat_idx = {cat: idx for idx, cat in enumerate(overall_categories)}
    subset_accs = {
        subset: {"2D": MetricAccumulator(EvalParams("2D"), dataset.categories), "3D": MetricAccumulator(EvalParams("3D"), dataset.categories)}
        for subset, dataset in datasets.items()
    }
    subset_cat_indices = {
        subset: {cat: idx for idx, cat in enumerate(dataset.categories)}
        for subset, dataset in datasets.items()
    }
    out: dict[str, Any] = {
        "per_subset": {},
        "overall": {},
        "iou_backend": "wilddet3d_vis4d",
        "parallel_worker_stats": stats,
    }
    overall_row_paths: dict[tuple[str, str, int], Path] = {}

    for item in stats:
        with Path(item["row_path"]).open("rb") as handle:
            worker_rows = pickle.load(handle)
        for subset, by_mode in worker_rows.items():
            for mode, by_key in by_mode.items():
                for (category, area_idx), rows in by_key.items():
                    if not rows:
                        continue
                    accumulate_rows(subset_accs[subset][mode], subset_cat_indices[subset][category], area_idx, rows)
                    key = (mode, category, area_idx)
                    path = overall_row_paths.get(key)
                    if path is None:
                        path = overall_row_dir / overall_rows_filename(mode, category, area_idx)
                        overall_row_paths[key] = path
                    with path.open("ab") as overall_handle:
                        pickle.dump(rows, overall_handle, protocol=pickle.HIGHEST_PROTOCOL)
        del worker_rows

    for mode in ("2D", "3D"):
        for category in overall_categories:
            for area_idx, _area in enumerate(EvalParams(mode).area_ranges):
                path = overall_row_paths.get((mode, category, area_idx))
                if path is None:
                    continue
                rows = load_pickle_chunks(path)
                if rows:
                    accumulate_rows(overall_acc[mode], overall_cat_idx[category], area_idx, rows)
                del rows

    if row_dir.exists():
        shutil.rmtree(row_dir)
        print(f"[fast][parallel] removed intermediate rows: {row_dir}", flush=True)
    if overall_row_dir.exists():
        shutil.rmtree(overall_row_dir)
        print(f"[fast][parallel] removed intermediate rows: {overall_row_dir}", flush=True)

    for subset, dataset in datasets.items():
        subset_pred = pred_groups.get(subset, {})
        subset_result: dict[str, Any] = {
            "n_images": len(dataset.images),
            "n_query_images": sum(1 for cats in dataset.query_categories_by_image.values() if cats),
            "n_detections": int(sum(len(group.scores) for by_img in subset_pred.values() for group in by_img.values())),
        }
        for mode in ("2D", "3D"):
            subset_result[mode] = subset_accs[subset][mode].summarize(per_class=per_class)
        out["per_subset"][subset] = subset_result

    for mode in ("2D", "3D"):
        out["overall"][mode] = overall_acc[mode].summarize(per_class=per_class)
    if per_class:
        per_cat = out["overall"]["3D"].get("per_category", {})
        out["overall"]["3D"]["Omni3D_In"] = mean_named_categories(per_cat, OMNI3D_IN)
        out["overall"]["3D"]["Omni3D_Out"] = mean_named_categories(per_cat, OMNI3D_OUT)
    return out


def overall_rows_filename(mode: str, category: str, area_idx: int) -> str:
    digest = hashlib.sha1(category.encode("utf-8")).hexdigest()[:12]
    slug = "".join(ch if ch.isalnum() else "_" for ch in category).strip("_")[:64] or "category"
    return f"{mode}_area{area_idx}_{slug}_{digest}.pkl"


def load_pickle_chunks(path: Path) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    with path.open("rb") as handle:
        while True:
            try:
                rows.extend(pickle.load(handle))
            except EOFError:
                break
    return rows


def build_parallel_category_tasks(
    *,
    datasets: Mapping[str, Any],
    gt_groups_by_subset: Mapping[str, Mapping[tuple[str, str], GTGroup]],
    pred_groups: Mapping[str, Mapping[str, Mapping[str, PredGroup]]],
    n_workers: int,
) -> list[list[tuple[str, str]]]:
    weighted_tasks: list[tuple[int, str, str]] = []
    for subset, dataset in datasets.items():
        subset_pred = pred_groups.get(subset, {})
        for category in dataset.categories:
            pred_weight = sum(len(group.scores) for group in subset_pred.get(category, {}).values())
            gt_weight = sum(len(group.ids) for (image_id, cat), group in gt_groups_by_subset[subset].items() if cat == category)
            image_weight = len(subset_pred.get(category, {}))
            weight = int(pred_weight + 20 * gt_weight + 100 * image_weight)
            weighted_tasks.append((max(weight, 1), subset, category))
    heap = [(0, idx, []) for idx in range(max(int(n_workers), 1))]
    heapq.heapify(heap)
    for weight, subset, category in sorted(weighted_tasks, reverse=True):
        total, idx, bucket = heapq.heappop(heap)
        bucket.append((subset, category))
        heapq.heappush(heap, (total + weight, idx, bucket))
    return [bucket for _total, _idx, bucket in sorted(heap, key=lambda item: item[1])]


_PARALLEL_GLOBALS: dict[str, Any] = {}


def _parallel_worker_init(payload: Mapping[str, Any]) -> None:
    _PARALLEL_GLOBALS.clear()
    _PARALLEL_GLOBALS.update(payload)


def _parallel_category_worker(args: Mapping[str, Any]) -> dict[str, Any]:
    worker_idx = int(args["worker_idx"])
    device = str(args["device"])
    tasks = list(args["tasks"])
    row_path = Path(str(args["row_path"]))
    t0 = time.perf_counter()
    datasets = _PARALLEL_GLOBALS["datasets"]
    gt_groups_by_subset = _PARALLEL_GLOBALS["gt_groups_by_subset"]
    pred_groups = _PARALLEL_GLOBALS["pred_groups"]
    rows_by_subset: dict[str, dict[str, dict[tuple[str, int], list[Mapping[str, Any]]]]] = defaultdict(lambda: {"2D": defaultdict(list), "3D": defaultdict(list)})

    for subset, category in tasks:
        dataset = datasets[subset]
        gt_groups = gt_groups_by_subset[subset]
        subset_pred = pred_groups.get(subset, {})
        for mode in ("2D", "3D"):
            params = EvalParams(mode)
            image_ids = set(subset_pred.get(category, {}).keys())
            image_ids.update(image_id for (image_id, cat) in gt_groups if cat == category)
            if not image_ids:
                continue
            cached_rows = [
                prepare_image_fast(
                    pred=subset_pred.get(category, {}).get(image_id),
                    gt=gt_groups.get((image_id, category)),
                    mode=mode,
                    eval_prox=subset in EVAL_PROX_SUBSETS,
                    metric_device=device,
                )
                for image_id in sorted(image_ids)
            ]
            cached_rows = [row for row in cached_rows if row is not None]
            if not cached_rows:
                continue
            for area_idx, (_, low, high) in enumerate(params.area_ranges):
                rows = [
                    evaluate_cached_image_fast(
                        cache=cache,
                        mode=mode,
                        area_range=(low, high),
                        thresholds=params.iou_thresholds,
                        compute_errors=(mode == "3D" and area_idx == 0),
                    )
                    for cache in cached_rows
                ]
                rows = [row for row in rows if row is not None]
                if rows:
                    rows_by_subset[subset][mode][(category, area_idx)].extend(rows)

    plain_rows = {
        subset: {
            mode: dict(by_key)
            for mode, by_key in by_mode.items()
        }
        for subset, by_mode in rows_by_subset.items()
    }
    with row_path.open("wb") as handle:
        pickle.dump(plain_rows, handle, protocol=pickle.HIGHEST_PROTOCOL)
    n_rows = sum(len(rows) for by_mode in plain_rows.values() for by_key in by_mode.values() for rows in by_key.values())
    return {
        "worker_idx": worker_idx,
        "device": device,
        "n_categories": len(tasks),
        "n_rows": int(n_rows),
        "row_path": str(row_path),
        "seconds": time.perf_counter() - t0,
    }


def evaluate_fast(
    *,
    datasets: Mapping[str, Any],
    gt_groups_by_subset: Mapping[str, Mapping[tuple[str, str], GTGroup]],
    pred_groups: Mapping[str, Mapping[str, Mapping[str, PredGroup]]],
    metric_device: str | None,
    per_class: bool,
) -> dict[str, Any]:
    overall_categories = sorted({cat for dataset in datasets.values() for cat in dataset.categories})
    overall_acc = {"2D": MetricAccumulator(EvalParams("2D"), overall_categories), "3D": MetricAccumulator(EvalParams("3D"), overall_categories)}
    overall_cat_idx = {cat: idx for idx, cat in enumerate(overall_categories)}
    overall_rows: dict[str, dict[tuple[str, int], list[Mapping[str, Any]]]] = {
        "2D": defaultdict(list),
        "3D": defaultdict(list),
    }
    out: dict[str, Any] = {"per_subset": {}, "overall": {}, "iou_backend": "wilddet3d_vis4d"}

    for subset, dataset in datasets.items():
        print(f"[fast] subset={subset}", flush=True)
        gt_groups = gt_groups_by_subset[subset]
        subset_pred = pred_groups.get(subset, {})
        subset_result: dict[str, Any] = {
            "n_images": len(dataset.images),
            "n_query_images": sum(1 for cats in dataset.query_categories_by_image.values() if cats),
            "n_detections": int(sum(len(group.scores) for by_img in subset_pred.values() for group in by_img.values())),
        }
        for mode in ("2D", "3D"):
            params = EvalParams(mode)
            subset_acc = MetricAccumulator(params, dataset.categories)
            subset_cat_idx = {cat: idx for idx, cat in enumerate(dataset.categories)}
            for category in dataset.categories:
                image_ids = set(subset_pred.get(category, {}).keys())
                image_ids.update(image_id for (image_id, cat) in gt_groups if cat == category)
                if not image_ids:
                    continue
                cached_rows = [
                    prepare_image_fast(
                        pred=subset_pred.get(category, {}).get(image_id),
                        gt=gt_groups.get((image_id, category)),
                        mode=mode,
                        eval_prox=subset in EVAL_PROX_SUBSETS,
                        metric_device=metric_device,
                    )
                    for image_id in sorted(image_ids)
                ]
                cached_rows = [row for row in cached_rows if row is not None]
                if not cached_rows:
                    continue
                for area_idx, (_, low, high) in enumerate(params.area_ranges):
                    rows = [
                        evaluate_cached_image_fast(
                            cache=cache,
                            mode=mode,
                            area_range=(low, high),
                            thresholds=params.iou_thresholds,
                            compute_errors=(mode == "3D" and area_idx == 0),
                        )
                        for cache in cached_rows
                    ]
                    rows = [row for row in rows if row is not None]
                    if not rows:
                        continue
                    accumulate_rows(subset_acc, subset_cat_idx[category], area_idx, rows)
                    overall_rows[mode][(category, area_idx)].extend(rows)
            subset_result[mode] = subset_acc.summarize(per_class=per_class)
        out["per_subset"][subset] = subset_result

    for mode in ("2D", "3D"):
        for (category, area_idx), rows in overall_rows[mode].items():
            accumulate_rows(overall_acc[mode], overall_cat_idx[category], area_idx, rows)
        out["overall"][mode] = overall_acc[mode].summarize(per_class=per_class)
    if per_class:
        per_cat = out["overall"]["3D"].get("per_category", {})
        out["overall"]["3D"]["Omni3D_In"] = mean_named_categories(per_cat, OMNI3D_IN)
        out["overall"]["3D"]["Omni3D_Out"] = mean_named_categories(per_cat, OMNI3D_OUT)
    return out


def prepare_image_fast(
    *,
    pred: PredGroup | None,
    gt: GTGroup | None,
    mode: str,
    eval_prox: bool,
    metric_device: str | None,
) -> ImageEvalCache | None:
    d_count = 0 if pred is None else int(len(pred.scores))
    g_count = 0 if gt is None else int(len(gt.ids))
    if d_count == 0 and g_count == 0:
        return None

    dt_scores = (
        np.asarray([], dtype=np.float64)
        if pred is None
        else (
            pred.scores3d if mode == "3D" else pred.scores
        ).astype(np.float64)
    )
    if pred is not None and d_count:
        order = np.argsort(-dt_scores, kind="mergesort")
        pred = take_pred(pred, order)
        dt_scores = pred.scores3d if mode == "3D" else pred.scores

    ious = np.zeros((d_count, g_count), dtype=np.float64)
    proximity = None
    if d_count and g_count and pred is not None and gt is not None:
        if mode == "2D":
            ious = iou2d_numpy(pred.bbox, gt.bbox)
        else:
            ious = iou3d_fast(pred, gt, np.arange(g_count, dtype=np.int64), device=metric_device)
        if eval_prox:
            proximity = iou2d_numpy(pred.bbox, gt.bbox) > 0.3

    return ImageEvalCache(pred=pred, gt=gt, dt_scores=dt_scores, ious=ious, proximity=proximity)


def evaluate_cached_image_fast(
    *,
    cache: ImageEvalCache,
    mode: str,
    area_range: tuple[float, float],
    thresholds: np.ndarray,
    compute_errors: bool,
) -> dict[str, Any] | None:
    pred = cache.pred
    gt = cache.gt
    d_count = 0 if pred is None else int(len(pred.scores))
    g_count = 0 if gt is None else int(len(gt.ids))
    if d_count == 0 and g_count == 0:
        return None

    t_count = len(thresholds)
    low, high = area_range
    gt_ignore = np.zeros((g_count,), dtype=bool)
    if gt is not None:
        values = gt.area if mode == "2D" else gt.depth
        base_ignore = gt.ignore2d if mode == "2D" else gt.ignore3d
        gt_ignore = base_ignore | (values < low) | (values > high)
        gt_order = np.argsort(gt_ignore.astype(np.int32), kind="mergesort")
        gt_ignore = gt_ignore[gt_order]
    else:
        gt_order = np.asarray([], dtype=np.int64)

    dt_scores = cache.dt_scores
    ious = cache.ious[:, gt_order] if cache.ious.size and gt_order.size else cache.ious
    proximity = cache.proximity[:, gt_order] if cache.proximity is not None and cache.proximity.size and gt_order.size else cache.proximity

    gtm = np.zeros((t_count, g_count), dtype=np.float64)
    dtm = np.zeros((t_count, d_count), dtype=np.float64)
    tem = np.ones((t_count, d_count), dtype=np.float64)
    sem = np.ones((t_count, d_count), dtype=np.float64)
    oem = np.ones((t_count, d_count), dtype=np.float64)
    oem_sym = np.ones((t_count, d_count), dtype=np.float64)
    oem_c = np.ones((t_count, d_count), dtype=np.float64)
    dt_ignore = np.zeros((t_count, d_count), dtype=bool)

    if ious.size and gt is not None and pred is not None:
        gt_ids = gt.ids[gt_order]
        if _match_detections_numba is not None:
            prox = proximity if proximity is not None else np.zeros((d_count, g_count), dtype=bool)
            matches, gtm_int, dt_ignore = _match_detections_numba(
                np.ascontiguousarray(ious, dtype=np.float64),
                np.ascontiguousarray(gt_ignore, dtype=np.bool_),
                np.ascontiguousarray(prox, dtype=np.bool_),
                proximity is not None,
                np.ascontiguousarray(thresholds, dtype=np.float64),
            )
            gtm = gtm_int.astype(np.float64)
            matched_t, matched_d = np.nonzero(matches >= 0)
            if matched_t.size:
                matched_g = matches[matched_t, matched_d]
                dtm[matched_t, matched_d] = gt_ids[matched_g].astype(np.float64)
                if compute_errors:
                    for tind, dind, match in zip(matched_t.tolist(), matched_d.tolist(), matched_g.tolist()):
                        fill_errors_fast(pred, int(dind), gt, int(gt_order[match]), float(thresholds[tind]), tem, sem, oem, oem_sym, oem_c, int(tind))
        else:
            for tind, threshold in enumerate(thresholds):
                for dind in range(d_count):
                    best = min(float(threshold), 1.0 - 1e-10)
                    match = -1
                    for gind in range(g_count):
                        if proximity is not None and not bool(proximity[dind, gind]):
                            continue
                        if gtm[tind, gind] > 0:
                            continue
                        if match > -1 and not gt_ignore[match] and gt_ignore[gind]:
                            break
                        if ious[dind, gind] < best:
                            continue
                        best = float(ious[dind, gind])
                        match = gind
                    if match < 0:
                        continue
                    dt_ignore[tind, dind] = gt_ignore[match]
                    dtm[tind, dind] = float(gt_ids[match])
                    gtm[tind, match] = float(dind + 1)
                    if compute_errors:
                        fill_errors_fast(pred, dind, gt, int(gt_order[match]), float(threshold), tem, sem, oem, oem_sym, oem_c, tind)

    if pred is not None and d_count:
        dt_values = pred.area if mode == "2D" else pred.depth
        out_of_range = ((dt_values < low) | (dt_values > high)).reshape(1, d_count)
        dt_ignore = np.logical_or(dt_ignore, np.logical_and(dtm == 0, np.repeat(out_of_range, t_count, axis=0)))
    if proximity is not None and proximity.size:
        dt_far = proximity.any(axis=1) == 0
        dt_ignore = np.logical_or(dt_ignore, np.repeat(dt_far.reshape(1, d_count), t_count, axis=0))

    return {
        "dtMatches": dtm,
        "gtMatches": gtm,
        "dtScores": dt_scores.astype(np.float64),
        "gtIgnore": gt_ignore,
        "dtIgnore": dt_ignore,
        "dtTranslationError": tem,
        "dtScaleError": sem,
        "dtOrientationError": oem,
        "dtOrientationErrorSym": oem_sym,
        "dtOrientationErrorCanonical": oem_c,
    }


def accumulate_rows(acc: MetricAccumulator, cat_idx: int, area_idx: int, rows: Sequence[Mapping[str, Any]]) -> None:
    gt_ignore = np.concatenate([np.asarray(row["gtIgnore"], dtype=bool) for row in rows])
    positive_gt = int(np.count_nonzero(gt_ignore == 0))
    if positive_gt == 0:
        return
    r_count = len(acc.params.recall_thresholds)
    collect_errors = acc.params.mode == "3D" and area_idx == 0
    for max_idx, max_det in enumerate(acc.params.max_dets):
        dt_scores = np.concatenate([np.asarray(row["dtScores"], dtype=np.float64)[:max_det] for row in rows])
        if dt_scores.size == 0:
            acc.recall[:, cat_idx, area_idx, max_idx] = 0
            continue
        order = np.argsort(-dt_scores, kind="mergesort")
        dt_scores = dt_scores[order]
        dtm = np.concatenate([np.asarray(row["dtMatches"], dtype=np.float64)[:, :max_det] for row in rows], axis=1)[:, order]
        dt_ignore = np.concatenate([np.asarray(row["dtIgnore"], dtype=bool)[:, :max_det] for row in rows], axis=1)[:, order]
        if collect_errors:
            tem = np.concatenate([np.asarray(row["dtTranslationError"], dtype=np.float64)[:, :max_det] for row in rows], axis=1)[:, order]
            sem = np.concatenate([np.asarray(row["dtScaleError"], dtype=np.float64)[:, :max_det] for row in rows], axis=1)[:, order]
            oem = np.concatenate([np.asarray(row["dtOrientationError"], dtype=np.float64)[:, :max_det] for row in rows], axis=1)[:, order]
            oem_sym = np.concatenate([np.asarray(row["dtOrientationErrorSym"], dtype=np.float64)[:, :max_det] for row in rows], axis=1)[:, order]
            oem_c = np.concatenate([np.asarray(row["dtOrientationErrorCanonical"], dtype=np.float64)[:, :max_det] for row in rows], axis=1)[:, order]

        tps = np.logical_and(dtm > 0, np.logical_not(dt_ignore))
        fps = np.logical_and(dtm == 0, np.logical_not(dt_ignore))
        tp_sum = np.cumsum(tps, axis=1).astype(np.float64)
        fp_sum = np.cumsum(fps, axis=1).astype(np.float64)
        for t_idx, (tp, fp) in enumerate(zip(tp_sum, fp_sum)):
            nd = len(tp)
            if nd:
                rc = tp / positive_gt
                pr = tp / (fp + tp + np.spacing(1))
                acc.recall[t_idx, cat_idx, area_idx, max_idx] = rc[-1]
            else:
                rc = np.asarray([], dtype=np.float64)
                pr = np.asarray([], dtype=np.float64)
                acc.recall[t_idx, cat_idx, area_idx, max_idx] = 0
            q = np.zeros((r_count,), dtype=np.float64)
            ss = np.zeros((r_count,), dtype=np.float64)
            if collect_errors:
                trans = np.ones((r_count,), dtype=np.float64)
                rot = np.ones((r_count,), dtype=np.float64)
                rot_sym = np.ones((r_count,), dtype=np.float64)
                rot_c = np.ones((r_count,), dtype=np.float64)
                scale = np.ones((r_count,), dtype=np.float64)
            if nd:
                pr = pr.copy()
                for i in range(nd - 1, 0, -1):
                    if pr[i] > pr[i - 1]:
                        pr[i - 1] = pr[i]
                inds = np.searchsorted(rc, acc.params.recall_thresholds, side="left")
                for r_idx, pred_idx in enumerate(inds):
                    if pred_idx < nd:
                        q[r_idx] = pr[pred_idx]
                        ss[r_idx] = dt_scores[pred_idx]
                        if collect_errors:
                            trans[r_idx] = tem[t_idx, pred_idx]
                            rot[r_idx] = oem[t_idx, pred_idx]
                            rot_sym[r_idx] = oem_sym[t_idx, pred_idx]
                            rot_c[r_idx] = oem_c[t_idx, pred_idx]
                            scale[r_idx] = sem[t_idx, pred_idx]
            acc.precision[t_idx, :, cat_idx, area_idx, max_idx] = q
            acc.scores[t_idx, :, cat_idx, area_idx, max_idx] = ss
            if collect_errors:
                acc.trans_tp_errors[t_idx, :, cat_idx, area_idx, max_idx] = trans
                acc.rot_tp_errors[t_idx, :, cat_idx, area_idx, max_idx] = rot
                acc.rot_sym_tp_errors[t_idx, :, cat_idx, area_idx, max_idx] = rot_sym
                acc.rot_canonical_tp_errors[t_idx, :, cat_idx, area_idx, max_idx] = rot_c
                acc.scale_tp_errors[t_idx, :, cat_idx, area_idx, max_idx] = scale


def iou2d_numpy(dt: np.ndarray, gt: np.ndarray) -> np.ndarray:
    dx1 = dt[:, 0:1]
    dy1 = dt[:, 1:2]
    dx2 = dx1 + dt[:, 2:3]
    dy2 = dy1 + dt[:, 3:4]
    gx1 = gt[:, 0][None, :]
    gy1 = gt[:, 1][None, :]
    gx2 = gx1 + gt[:, 2][None, :]
    gy2 = gy1 + gt[:, 3][None, :]
    inter = np.maximum(np.minimum(dx2, gx2) - np.maximum(dx1, gx1), 0.0) * np.maximum(np.minimum(dy2, gy2) - np.maximum(dy1, gy1), 0.0)
    area_dt = np.maximum(dt[:, 2:3], 0.0) * np.maximum(dt[:, 3:4], 0.0)
    area_gt = (np.maximum(gt[:, 2], 0.0) * np.maximum(gt[:, 3], 0.0))[None, :]
    union = area_dt + area_gt - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float64)


def iou3d_fast(pred: PredGroup, gt: GTGroup, gt_order: np.ndarray, *, device: str | None) -> np.ndarray:
    # Each scoring process must initialize the metric-only official namespace.
    # A preflight in a separate Python process does not carry sys.modules over.
    if "wilddet3d" not in sys.modules:
        from evalkit.native import official_identity
        official_identity()
    from wilddet3d.ops.box3d import box3d_overlap
    target = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    with torch.inference_mode():
        pred_corners = pred_corners_torch(pred, target)
        gt_corners = torch.as_tensor(gt.corners[gt_order], dtype=torch.float32, device=target)
        return box3d_overlap(pred_corners, gt_corners).cpu().numpy().astype(np.float64)


def pred_corners_torch(pred: PredGroup, device: torch.device) -> torch.Tensor:
    center = torch.as_tensor(pred.center, dtype=torch.float32, device=device)
    dims = torch.as_tensor(pred.dims, dtype=torch.float32, device=device)
    rot = torch.as_tensor(pred.rot_sincos, dtype=torch.float32, device=device)
    rot = normalize_sincos_01_torch(rot)
    sr, cr, sp, cp, sy, cy = (rot * 2.0 - 1.0).unbind(dim=1)
    zeros = torch.zeros_like(sr)
    ones = torch.ones_like(sr)
    rx = torch.stack([ones, zeros, zeros, zeros, cr, -sr, zeros, sr, cr], dim=1).reshape(-1, 3, 3)
    ry = torch.stack([cp, zeros, sp, zeros, ones, zeros, -sp, zeros, cp], dim=1).reshape(-1, 3, 3)
    rz = torch.stack([cy, -sy, zeros, sy, cy, zeros, zeros, zeros, ones], dim=1).reshape(-1, 3, 3)
    r = rz @ ry @ rx
    width, height, length = dims[:, 0], dims[:, 1], dims[:, 2]
    local = torch.stack(
        [
            torch.stack([length, -height, width], dim=1),
            torch.stack([-length, -height, width], dim=1),
            torch.stack([-length, height, width], dim=1),
            torch.stack([length, height, width], dim=1),
            torch.stack([length, -height, -width], dim=1),
            torch.stack([-length, -height, -width], dim=1),
            torch.stack([-length, height, -width], dim=1),
            torch.stack([length, height, -width], dim=1),
        ],
        dim=1,
    ) * 0.5
    return torch.matmul(local, r.transpose(1, 2)) + center[:, None, :]


def valid_pytorch3d_box_mask(corners: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    if corners.numel() == 0:
        return torch.zeros((corners.shape[0],), dtype=torch.bool, device=corners.device)
    finite = torch.isfinite(corners).flatten(1).all(dim=1)
    triangles = _TRIANGLE_INDEX_CACHE.get(corners.device)
    if triangles is None:
        triangles = torch.tensor(
            [
                [0, 1, 2],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [1, 5, 6],
                [1, 6, 2],
                [0, 4, 7],
                [0, 7, 3],
                [3, 2, 6],
                [3, 6, 7],
                [0, 1, 5],
                [0, 4, 5],
            ],
            dtype=torch.long,
            device=corners.device,
        )
        _TRIANGLE_INDEX_CACHE[corners.device] = triangles
    verts = corners.index_select(dim=1, index=triangles.reshape(-1))
    v0, v1, v2 = verts.reshape(corners.shape[0], triangles.shape[0], 3, 3).unbind(2)
    areas = torch.cross(v1 - v0, v2 - v0, dim=-1).norm(dim=-1) * 0.5
    return finite & (areas >= eps).all(dim=1)


def fill_errors_fast(
    pred: PredGroup,
    dind: int,
    gt: GTGroup,
    gind: int,
    threshold: float,
    tem: np.ndarray,
    sem: np.ndarray,
    oem: np.ndarray,
    oem_sym: np.ndarray,
    oem_c: np.ndarray,
    tind: int,
) -> None:
    det_dims = pred.dims[dind].astype(np.float64)
    gt_dims = gt.dims[gind].astype(np.float64)
    gt_radius = float(np.linalg.norm(gt_dims) / 2.0)
    tem[tind, dind] = float(np.linalg.norm(pred.center[dind] - gt.center[gind]) / (gt_radius * threshold + 1e-6))
    try:
        det_rot = pred_rotation_numpy(pred.rot_sincos[dind])
        gt_rot = gt.rot[gind].astype(np.float64)
        angle = rotation_angle(det_rot, gt_rot)
        oem[tind, dind] = angle / math.pi
        oem_sym[tind, dind] = min(angle, math.pi - angle) / (math.pi / 2.0)
        oem_c[tind, dind] = rotation_angle(canonicalize_rotation(det_rot, det_dims), canonicalize_rotation(gt_rot, gt_dims)) / math.pi
    except Exception:
        oem[tind, dind] = oem_sym[tind, dind] = oem_c[tind, dind] = 1.0
    min_whl = np.minimum(det_dims, gt_dims)
    inter = float(np.prod(min_whl))
    union = float(np.prod(gt_dims) + np.prod(det_dims) - inter)
    sem[tind, dind] = 1.0 - (inter / union if union > 0 else 0.0)


def normalize_sincos_01_torch(rot: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if rot.shape[-1] != 6:
        raise ValueError(f"rotation_sincos must end with 6 values, got {tuple(rot.shape)}")
    pairs = (rot * 2.0 - 1.0).reshape(*rot.shape[:-1], 3, 2)
    norms = torch.linalg.vector_norm(pairs, dim=-1, keepdim=True)
    degenerate = norms <= float(eps)
    unit_pairs = pairs / torch.where(degenerate, torch.ones_like(norms), norms)
    fallback = torch.zeros_like(unit_pairs)
    fallback[..., 1] = 1.0
    unit_pairs = torch.where(degenerate, fallback, unit_pairs)
    return ((unit_pairs.reshape(*rot.shape[:-1], 6) + 1.0) * 0.5).clamp(0.0, 1.0)


def normalize_sincos_01_numpy(rot: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    encoded = np.asarray(rot, dtype=np.float64)
    if encoded.shape[-1] != 6:
        raise ValueError(f"rotation_sincos must end with 6 values, got {encoded.shape}")
    pairs = (encoded * 2.0 - 1.0).reshape(*encoded.shape[:-1], 3, 2)
    norms = np.linalg.norm(pairs, axis=-1, keepdims=True)
    degenerate = norms <= float(eps)
    unit_pairs = pairs / np.where(degenerate, 1.0, norms)
    fallback = np.zeros_like(unit_pairs)
    fallback[..., 1] = 1.0
    unit_pairs = np.where(degenerate, fallback, unit_pairs)
    return np.clip((unit_pairs.reshape(*encoded.shape[:-1], 6) + 1.0) * 0.5, 0.0, 1.0)


def pred_rotation_numpy(rot: np.ndarray) -> np.ndarray:
    normalized = normalize_sincos_01_numpy(rot)
    sr, cr, sp, cp, sy, cy = [float(v * 2.0 - 1.0) for v in normalized]
    rx = np.asarray([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.asarray([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.asarray([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def take_pred(pred: PredGroup, order: np.ndarray) -> PredGroup:
    return PredGroup(
        scores=pred.scores[order],
        scores3d=pred.scores3d[order],
        bbox=pred.bbox[order],
        area=pred.area[order],
        center=pred.center[order],
        dims=pred.dims[order],
        rot_sincos=pred.rot_sincos[order],
        depth=pred.depth[order],
    )


def xyxy_to_xywh(value: Any) -> list[float]:
    arr = np.asarray(value if value is not None else [0, 0, 0, 0], dtype=np.float64).reshape(-1)
    if arr.size < 4:
        return [0.0, 0.0, 0.0, 0.0]
    x1, y1, x2, y2 = arr[:4].tolist()
    return [float(x1), float(y1), float(max(x2 - x1, 0.0)), float(max(y2 - y1, 0.0))]


def prediction_bbox_xywh(pred: Mapping[str, Any]) -> list[float]:
    bbox_xywh = pred.get("bbox")
    if bbox_xywh is not None and pred.get("box2d_xyxy_pixel") is None and pred.get("bbox2D") is None and pred.get("bbox_xyxy") is None:
        arr = np.asarray(bbox_xywh, dtype=np.float64).reshape(-1)
        if arr.size >= 4:
            return [float(v) for v in arr[:4]]
    return xyxy_to_xywh(pred.get("box2d_xyxy_pixel") or pred.get("bbox2D") or pred.get("bbox_xyxy") or bbox_xywh)


def finite(value: Any, n: int, default: float = 0.0) -> list[float]:
    if value is None:
        return [float(default)] * n
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size < n or not np.isfinite(arr[:n]).all():
        return [float(default)] * n
    return arr[:n].astype(np.float64).tolist()


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(jsonable(data), handle, indent=2, ensure_ascii=False, allow_nan=True)


def jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


if __name__ == "__main__":
    main()
