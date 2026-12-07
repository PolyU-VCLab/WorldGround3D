"""WildDet3D-style Omni3D dataset loading and metric accumulation helpers.

This module ports the evaluation semantics used by WildDet3D:

- Omni3D JSON annotations are filtered through COCO3D-style ``ignore2D`` and
  ``ignore3D`` flags instead of being dropped eagerly.
- 2D AP follows COCO thresholds 0.50:0.95.
- 3D AP follows Omni3D thresholds 0.05:0.50 and reports AP15/AP25/AP50 plus
  near/medium/far depth splits.
- Objectron and SUNRGBD use WildDet3D's proximity evaluation: detections far
  from same-category GT 2D boxes are ignored for non-exhaustive annotation.

The 3D IoU implementation used by the fast metric path is intentionally kept in
``tools/evaluate_omni3d_wilddet3d_fast.py`` and is PyTorch3D-only.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .omni3d_constants import DATASET_CATEGORIES
RECALL_THRESHOLDS = np.linspace(0.0, 1.0, 101)
IOU_THRESHOLDS_2D = np.linspace(0.50, 0.95, 10)
IOU_THRESHOLDS_3D = np.linspace(0.05, 0.50, 10)
MAX_DETS = (1, 10, 100)
AREA_RANGES_2D = (
    ("all", 0.0, 1e10),
    ("small", 0.0, 32.0**2),
    ("medium", 32.0**2, 96.0**2),
    ("large", 96.0**2, 1e10),
)
DEPTH_RANGES_3D = (
    ("all", 0.0, 1e5),
    ("near", 0.0, 10.0),
    ("medium", 10.0, 35.0),
    ("far", 35.0, 1e5),
)

SUBSET_TO_DATASET_NAME = {
    "kitti": "KITTI_test",
    "nuscenes": "nuScenes_test",
    "sunrgbd": "SUNRGBD_test",
    "hypersim": "Hypersim_test",
    "arkitscenes": "ARKitScenes_test",
    "objectron": "Objectron_test",
}
DATASET_NAME_TO_SUBSET = {value: key for key, value in SUBSET_TO_DATASET_NAME.items()}
JSON_BY_SUBSET = {
    "arkitscenes": "ARKitScenes_test.json",
    "hypersim": "Hypersim_test.json",
    "kitti": "KITTI_test.json",
    "objectron": "Objectron_test.json",
    "sunrgbd": "SUNRGBD_test.json",
    "nuscenes": "nuScenes_test.json",
}
EVAL_PROX_SUBSETS = {"objectron", "sunrgbd"}

OMNI3D_IN = {
    "stationery",
    "sink",
    "table",
    "floor mat",
    "bottle",
    "bookcase",
    "bin",
    "blinds",
    "pillow",
    "bicycle",
    "refrigerator",
    "night stand",
    "chair",
    "sofa",
    "books",
    "oven",
    "towel",
    "cabinet",
    "window",
    "curtain",
    "bathtub",
    "laptop",
    "desk",
    "television",
    "clothes",
    "stove",
    "cup",
    "shelves",
    "box",
    "shoes",
    "mirror",
    "door",
    "picture",
    "lamp",
    "machine",
    "counter",
    "bed",
    "toilet",
}
OMNI3D_OUT = {
    "cyclist",
    "pedestrian",
    "trailer",
    "bus",
    "motorcycle",
    "car",
    "barrier",
    "truck",
    "van",
    "traffic cone",
    "bicycle",
}


@dataclass
class WildDet3DDataset:
    subset: str
    dataset_name: str
    images: dict[str, dict[str, Any]]
    categories: list[str]
    gts_by_img_cat: dict[tuple[str, str], list[dict[str, Any]]]
    query_categories_by_image: dict[str, list[str]]
    eval_prox: bool

    @property
    def image_ids(self) -> list[str]:
        return sorted(self.images)


def load_wilddet3d_datasets(
    *,
    json_root: str | Path,
    subsets: Sequence[str],
    truncation_thres: float = 0.33333333,
    visibility_thres: float = 0.33333333,
    min_height_thres: float = 0.0625,
    max_height_thres: float = 1.50,
    max_depth: float = 1e8,
) -> dict[str, WildDet3DDataset]:
    root = Path(json_root)
    return {
        subset: load_wilddet3d_dataset(
            root / JSON_BY_SUBSET[subset],
            subset=subset,
            truncation_thres=truncation_thres,
            visibility_thres=visibility_thres,
            min_height_thres=min_height_thres,
            max_height_thres=max_height_thres,
            max_depth=max_depth,
        )
        for subset in subsets
    }


def filter_wilddet3d_datasets(
    datasets: Mapping[str, WildDet3DDataset],
    image_ids_by_subset: Mapping[str, Iterable[Any]],
) -> dict[str, WildDet3DDataset]:
    """Restrict loaded Omni3D datasets to selected image ids.

    This is useful for sampled visualization runs. Full
    WildDet3D evaluation should pass the unfiltered datasets.
    """
    filtered = {}
    for subset, dataset in datasets.items():
        selected = {str(image_id) for image_id in image_ids_by_subset.get(subset, [])}
        if not selected:
            filtered[subset] = WildDet3DDataset(
                subset=dataset.subset,
                dataset_name=dataset.dataset_name,
                images={},
                categories=list(dataset.categories),
                gts_by_img_cat={},
                query_categories_by_image={},
                eval_prox=dataset.eval_prox,
            )
            continue
        filtered[subset] = WildDet3DDataset(
            subset=dataset.subset,
            dataset_name=dataset.dataset_name,
            images={image_id: image for image_id, image in dataset.images.items() if image_id in selected},
            categories=list(dataset.categories),
            gts_by_img_cat={
                key: list(value)
                for key, value in dataset.gts_by_img_cat.items()
                if key[0] in selected
            },
            query_categories_by_image={
                image_id: list(categories)
                for image_id, categories in dataset.query_categories_by_image.items()
                if image_id in selected
            },
            eval_prox=dataset.eval_prox,
        )
    return filtered


def load_wilddet3d_dataset(
    json_path: str | Path,
    *,
    subset: str,
    truncation_thres: float = 0.33333333,
    visibility_thres: float = 0.33333333,
    min_height_thres: float = 0.0625,
    max_height_thres: float = 1.50,
    max_depth: float = 1e8,
) -> WildDet3DDataset:
    subset = normalize_subset(subset)
    with Path(json_path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    id_to_cat = {cat["id"]: str(cat["name"]) for cat in data.get("categories", [])}
    allowed = set(DATASET_CATEGORIES.get(subset, ()))
    images: dict[str, dict[str, Any]] = {}
    image_heights: dict[str, int] = {}
    for image in data.get("images", []):
        image_id = str(image["id"])
        images[image_id] = dict(image)
        image_heights[image_id] = int(image.get("height") or 0)

    gts_by_img_cat: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    query_categories_by_image: dict[str, set[str]] = defaultdict(set)
    next_ann_id = 1
    for ann in data.get("annotations", []):
        image_id = str(ann.get("image_id"))
        if image_id not in images:
            continue
        category = str(ann.get("category_name") or id_to_cat.get(ann.get("category_id"), "unknown"))
        if allowed and category not in allowed:
            continue
        bbox_xywh = select_bbox_xywh(ann)
        if bbox_xywh is None:
            continue
        ignore = coco3d_ignore(
            ann,
            bbox_xywh,
            image_height=image_heights.get(image_id, 0),
            truncation_thres=truncation_thres,
            visibility_thres=visibility_thres,
            min_height_thres=min_height_thres,
            max_height_thres=max_height_thres,
            max_depth=max_depth,
        )
        gt = {
            "id": int(ann.get("id") or next_ann_id),
            "image_id": image_id,
            "image_key": f"{subset}:{image_id}",
            "subset": subset,
            "category": category,
            "bbox": bbox_xywh,
            "area": float(max(bbox_xywh[2], 0.0) * max(bbox_xywh[3], 0.0)),
            "bbox3D": np.asarray(ann.get("bbox3D_cam"), dtype=np.float64).reshape(8, 3),
            "center_cam": finite_list(ann.get("center_cam"), 3, default=(0.0, 0.0, 0.0)),
            "dimensions": finite_list(ann.get("dimensions"), 3, default=(0.0, 0.0, 0.0)),
            "R_cam": rotation_matrix_from_ann(ann),
            "depth": float(finite_list(ann.get("center_cam"), 3, default=(0.0, 0.0, 0.0))[2]),
            "ignore2D": bool(ignore),
            "ignore3D": bool(ignore),
        }
        next_ann_id = max(next_ann_id + 1, int(gt["id"]) + 1)
        gts_by_img_cat[(image_id, category)].append(gt)
        if not ignore:
            query_categories_by_image[image_id].add(category)

    return WildDet3DDataset(
        subset=subset,
        dataset_name=SUBSET_TO_DATASET_NAME[subset],
        images=images,
        categories=sorted(allowed),
        gts_by_img_cat={key: list(value) for key, value in gts_by_img_cat.items()},
        query_categories_by_image={key: sorted(value) for key, value in query_categories_by_image.items()},
        eval_prox=subset in EVAL_PROX_SUBSETS,
    )


def select_bbox_xywh(ann: Mapping[str, Any]) -> list[float] | None:
    # Official COCO3D defaults: modal_2D_boxes=False, trunc_2D_boxes=True.
    if "bbox2D_trunc" in ann and not np.all(np.asarray(ann["bbox2D_trunc"]) == -1):
        value = ann["bbox2D_trunc"]
    elif ann["bbox2D_proj"][0] != -1:
        value = ann["bbox2D_proj"]
    elif ann["bbox2D_tight"][0] != -1:
        value = ann["bbox2D_tight"]
    else:
        return None
    x1, y1, x2, y2 = value
    return [float(x1), float(y1), float(x2-x1), float(y2-y1)]


def coco3d_ignore(
    ann: Mapping[str, Any],
    bbox_xywh: Sequence[float],
    *,
    image_height: int,
    truncation_thres: float,
    visibility_thres: float,
    min_height_thres: float,
    max_height_thres: float,
    max_depth: float,
) -> bool:
    ignore = bool(ann.get("behind_camera", False))
    ignore = ignore or not bool(ann.get("valid3D", True))
    if ignore:
        return True

    dims = finite_list(ann.get("dimensions"), 3, default=(0.0, 0.0, 0.0))
    center = finite_list(ann.get("center_cam"), 3, default=(0.0, 0.0, 0.0))
    ignore = ignore or dims[0] <= 0 or dims[1] <= 0 or dims[2] <= 0
    ignore = ignore or center[2] > max_depth

    if "lidar_pts" in ann:
        ignore = ignore or int(ann.get("lidar_pts") or 0) == 0
    if "segmentation_pts" in ann:
        ignore = ignore or int(ann.get("segmentation_pts") or 0) == 0
    if "depth_error" in ann:
        ignore = ignore or float(ann.get("depth_error") or 0.0) > 0.5

    height = float(bbox_xywh[3])
    if image_height > 0:
        ignore = ignore or height <= min_height_thres * image_height
        ignore = ignore or height >= max_height_thres * image_height

    truncation = float(ann.get("truncation", -1.0))
    visibility = float(ann.get("visibility", -1.0))
    ignore = ignore or (truncation >= 0 and truncation >= truncation_thres)
    ignore = ignore or (visibility >= 0 and visibility <= visibility_thres)
    ignore = ignore or str(ann.get("category_name", "")) in {"dontcare", "ignore", "void"}
    return bool(ignore)


@dataclass
class EvalParams:
    mode: str

    @property
    def iou_thresholds(self) -> np.ndarray:
        return IOU_THRESHOLDS_2D if self.mode == "2D" else IOU_THRESHOLDS_3D

    @property
    def recall_thresholds(self) -> np.ndarray:
        return RECALL_THRESHOLDS

    @property
    def max_dets(self) -> tuple[int, int, int]:
        return MAX_DETS

    @property
    def area_ranges(self) -> tuple[tuple[str, float, float], ...]:
        return AREA_RANGES_2D if self.mode == "2D" else DEPTH_RANGES_3D


class MetricAccumulator:
    def __init__(self, params: EvalParams, categories: Sequence[str]) -> None:
        self.params = params
        self.categories = list(categories)
        t_count = len(params.iou_thresholds)
        r_count = len(params.recall_thresholds)
        k_count = len(self.categories)
        a_count = len(params.area_ranges)
        m_count = len(params.max_dets)
        self.precision = -np.ones((t_count, r_count, k_count, a_count, m_count), dtype=np.float64)
        self.recall = -np.ones((t_count, k_count, a_count, m_count), dtype=np.float64)
        self.scores = -np.ones((t_count, r_count, k_count, a_count, m_count), dtype=np.float64)
        self.trans_tp_errors = -np.ones_like(self.precision)
        self.rot_tp_errors = -np.ones_like(self.precision)
        self.rot_sym_tp_errors = -np.ones_like(self.precision)
        self.rot_canonical_tp_errors = -np.ones_like(self.precision)
        self.scale_tp_errors = -np.ones_like(self.precision)

    def accumulate(self, evals_per_cat_area: Mapping[tuple[str, int], Sequence[Mapping[str, Any]]]) -> None:
        r_count = len(self.params.recall_thresholds)
        for cat_idx, category in enumerate(self.categories):
            for area_idx, _area in enumerate(self.params.area_ranges):
                rows = [row for row in evals_per_cat_area.get((category, area_idx), []) if row is not None]
                if not rows:
                    continue
                gt_ignore = np.concatenate([np.asarray(row["gtIgnore"], dtype=bool) for row in rows])
                positive_gt = int(np.count_nonzero(gt_ignore == 0))
                if positive_gt == 0:
                    continue
                for max_idx, max_det in enumerate(self.params.max_dets):
                    dt_scores = np.concatenate([np.asarray(row["dtScores"], dtype=np.float64)[:max_det] for row in rows])
                    if dt_scores.size == 0:
                        self.recall[:, cat_idx, area_idx, max_idx] = 0
                        continue
                    order = np.argsort(-dt_scores, kind="mergesort")
                    dt_scores = dt_scores[order]
                    dtm = np.concatenate([np.asarray(row["dtMatches"], dtype=np.float64)[:, :max_det] for row in rows], axis=1)[:, order]
                    dt_ignore = np.concatenate([np.asarray(row["dtIgnore"], dtype=bool)[:, :max_det] for row in rows], axis=1)[:, order]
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
                            self.recall[t_idx, cat_idx, area_idx, max_idx] = rc[-1]
                        else:
                            rc = np.asarray([], dtype=np.float64)
                            pr = np.asarray([], dtype=np.float64)
                            self.recall[t_idx, cat_idx, area_idx, max_idx] = 0
                        q = np.zeros((r_count,), dtype=np.float64)
                        ss = np.zeros((r_count,), dtype=np.float64)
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
                            inds = np.searchsorted(rc, self.params.recall_thresholds, side="left")
                            for r_idx, pred_idx in enumerate(inds):
                                if pred_idx < nd:
                                    q[r_idx] = pr[pred_idx]
                                    ss[r_idx] = dt_scores[pred_idx]
                                    trans[r_idx] = tem[t_idx, pred_idx]
                                    rot[r_idx] = oem[t_idx, pred_idx]
                                    rot_sym[r_idx] = oem_sym[t_idx, pred_idx]
                                    rot_c[r_idx] = oem_c[t_idx, pred_idx]
                                    scale[r_idx] = sem[t_idx, pred_idx]
                        self.precision[t_idx, :, cat_idx, area_idx, max_idx] = q
                        self.scores[t_idx, :, cat_idx, area_idx, max_idx] = ss
                        self.trans_tp_errors[t_idx, :, cat_idx, area_idx, max_idx] = trans
                        self.rot_tp_errors[t_idx, :, cat_idx, area_idx, max_idx] = rot
                        self.rot_sym_tp_errors[t_idx, :, cat_idx, area_idx, max_idx] = rot_sym
                        self.rot_canonical_tp_errors[t_idx, :, cat_idx, area_idx, max_idx] = rot_c
                        self.scale_tp_errors[t_idx, :, cat_idx, area_idx, max_idx] = scale

    def summarize(self, *, per_class: bool) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "mode": self.params.mode,
            "metrics": {},
            "per_category": {},
        }
        if self.params.mode == "2D":
            metric_names = ("AP", "AP50", "AP75", "AP95", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl")
            values = [
                self._summarize(ap=True),
                self._summarize(ap=True, iou_thr=0.50),
                self._summarize(ap=True, iou_thr=0.75),
                self._summarize(ap=True, iou_thr=0.95),
                self._summarize(ap=True, area_label="small"),
                self._summarize(ap=True, area_label="medium"),
                self._summarize(ap=True, area_label="large"),
                self._summarize(ap=False, max_det=1),
                self._summarize(ap=False, max_det=10),
                self._summarize(ap=False, max_det=100),
                self._summarize(ap=False, area_label="small"),
                self._summarize(ap=False, area_label="medium"),
                self._summarize(ap=False, area_label="large"),
            ]
        else:
            metric_names = ("AP", "AP15", "AP25", "AP50", "APn", "APm", "APf", "AR1", "AR10", "AR100", "ARn", "ARm", "ARf")
            values = [
                self._summarize(ap=True),
                self._summarize(ap=True, iou_thr=0.15),
                self._summarize(ap=True, iou_thr=0.25),
                self._summarize(ap=True, iou_thr=0.50),
                self._summarize(ap=True, area_label="near"),
                self._summarize(ap=True, area_label="medium"),
                self._summarize(ap=True, area_label="far"),
                self._summarize(ap=False, max_det=1),
                self._summarize(ap=False, max_det=10),
                self._summarize(ap=False, max_det=100),
                self._summarize(ap=False, area_label="near"),
                self._summarize(ap=False, area_label="medium"),
                self._summarize(ap=False, area_label="far"),
            ]
        summary["metrics"] = {name: float(value) for name, value in zip(metric_names, values)}
        if self.params.mode == "3D":
            summary["metrics"].update(self._error_metrics())
        if per_class:
            summary["per_category"] = self._per_category_ap()
        return summary

    def _summarize(self, *, ap: bool, iou_thr: float | None = None, area_label: str = "all", max_det: int = 100) -> float:
        area_idx = next(i for i, item in enumerate(self.params.area_ranges) if item[0] == area_label)
        max_idx = list(self.params.max_dets).index(max_det)
        if ap:
            values = self.precision
            if iou_thr is not None:
                t_idx = np.where(np.isclose(self.params.iou_thresholds, float(iou_thr)))[0]
                values = values[t_idx]
            values = values[:, :, :, area_idx, max_idx]
        else:
            values = self.recall
            if iou_thr is not None:
                t_idx = np.where(np.isclose(self.params.iou_thresholds, float(iou_thr)))[0]
                values = values[t_idx]
            values = values[:, :, area_idx, max_idx]
        valid = values[values > -1]
        return float(np.mean(valid)) if valid.size else -1.0

    def _per_category_ap(self) -> dict[str, float]:
        out = {}
        max_idx = list(self.params.max_dets).index(100)
        for idx, category in enumerate(self.categories):
            values = self.precision[:, :, idx, 0, max_idx]
            valid = values[values > -1]
            out[category] = float(np.mean(valid)) if valid.size else float("nan")
        return out

    def _error_metrics(self) -> dict[str, float]:
        max_idx = list(self.params.max_dets).index(100)
        area_idx = 0
        rot = self.rot_tp_errors[:, :, :, area_idx, max_idx]
        rot_sym = self.rot_sym_tp_errors[:, :, :, area_idx, max_idx]
        rot_c = self.rot_canonical_tp_errors[:, :, :, area_idx, max_idx]
        scale = self.scale_tp_errors[:, :, :, area_idx, max_idx]
        return {
            "ASE": mean_valid(scale),
            "AOE": mean_valid(rot),
            "AOE_Sym": mean_valid(rot_sym),
            "AOE_Canonical": mean_valid(rot_c),
        }


def canonicalize_rotation(r_cam: np.ndarray, dims_whl: Sequence[float]) -> np.ndarray:
    out = np.asarray(r_cam, dtype=np.float64).reshape(3, 3).copy()
    w, _h, length = [float(v) for v in dims_whl]
    if w > length:
        col0 = out[:, 0].copy()
        out[:, 0] = -out[:, 2]
        out[:, 2] = col0
    yaw = math.atan2(-out[2, 0], out[0, 0])
    if yaw < 0 or yaw > math.pi - 1e-4:
        out[:, 0] = -out[:, 0]
        out[:, 2] = -out[:, 2]
    return out


def rotation_angle(r_pred: np.ndarray, r_gt: np.ndarray) -> float:
    import torch
    from wilddet3d.ops.rotation import so3_relative_angle
    return float(so3_relative_angle(
        torch.as_tensor(np.asarray(r_pred))[None],
        torch.as_tensor(np.asarray(r_gt))[None], cos_bound=1e-2, eps=1e-3,
    ).item())


def rotation_matrix_from_ann(ann: Mapping[str, Any]) -> list[list[float]]:
    value = ann.get("R_cam")
    if value is not None:
        arr = np.asarray(value, dtype=np.float64)
        if arr.size == 9 and np.isfinite(arr).all():
            return arr.reshape(3, 3).tolist()
    return np.eye(3, dtype=np.float64).tolist()


def finite_list(value: Any, n: int, *, default: Sequence[float]) -> list[float]:
    if value is None:
        return [float(v) for v in default]
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size < n or not np.isfinite(arr[:n]).all():
        return [float(v) for v in default]
    return [float(v) for v in arr[:n]]


def mean_valid(values: np.ndarray) -> float:
    valid = values[values > -1]
    return float(np.mean(valid)) if valid.size else float("nan")


def mean_named_categories(per_category: Mapping[str, float], names: set[str]) -> float:
    values = [float(per_category[name]) for name in names if name in per_category and not math.isnan(float(per_category[name]))]
    return float(np.mean(values)) if values else float("nan")


def normalize_subset(value: Any) -> str:
    text = str(value or "").strip()
    if text in DATASET_NAME_TO_SUBSET:
        return DATASET_NAME_TO_SUBSET[text]
    text = text.lower().replace("-", "_")
    aliases = {
        "kitti_object": "kitti",
        "sun_rgbd": "sunrgbd",
        "nuscenes_test": "nuscenes",
        "kitti_test": "kitti",
        "sunrgbd_test": "sunrgbd",
        "hypersim_test": "hypersim",
        "arkitscenes_test": "arkitscenes",
        "objectron_test": "objectron",
    }
    return aliases.get(text, text)
