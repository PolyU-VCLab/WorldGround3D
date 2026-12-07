# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate_targetness_records(
    records: Iterable[Mapping[str, Any]],
    *,
    targetness_threshold: float = 0.5,
    calibration_bins: int = 10,
) -> dict[str, Any]:

    if not 0.0 <= float(targetness_threshold) <= 1.0:
        raise ValueError("targetness_threshold must be in [0,1]")
    true_positive = false_positive = false_negative = true_negative = 0
    calibration = _CalibrationAccumulator(calibration_bins)

    for record in records:
        category_present = record.get("category_present")
        for decision in record.get("raw_query_decisions") or ():
            if not bool(decision.get("valid", True)):
                continue
            if bool(decision.get("targetness_evaluation_ignored", False)):
                continue
            expected = decision.get("expected_targetness")
            if expected is None and category_present is False:
                expected = False
            probability = decision.get("targetness")
            if expected is None or not _finite_number(probability):
                continue
            label = bool(expected)
            value = float(probability)
            predicted = value >= float(targetness_threshold)
            true_positive += int(label and predicted)
            false_positive += int((not label) and predicted)
            false_negative += int(label and (not predicted))
            true_negative += int((not label) and (not predicted))
            calibration.update(label=label, probability=value)

    positive_count = true_positive + false_negative
    negative_count = true_negative + false_positive
    labeled_count = positive_count + negative_count
    return {
        "labeled_query_count": labeled_count,
        "labeled_targetness_positive_count": positive_count,
        "labeled_targetness_negative_count": negative_count,
        "targetness_threshold": float(targetness_threshold),
        "targetness_accuracy": _safe_ratio(
            true_positive + true_negative, labeled_count
        ),
        "targetness_precision": _safe_ratio(
            true_positive, true_positive + false_positive
        ),
        "targetness_recall": _safe_ratio(
            true_positive, true_positive + false_negative
        ),
        "targetness_calibration": calibration.summarize(),
    }


def evaluate_targetness_prediction_file(
    path: str | Path,
    *,
    targetness_threshold: float = 0.5,
    calibration_bins: int = 10,
) -> dict[str, Any]:
    def records() -> Iterable[Mapping[str, Any]]:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)

    return evaluate_targetness_records(
        records(),
        targetness_threshold=targetness_threshold,
        calibration_bins=calibration_bins,
    )


def label_targetness_record_from_geometry(
    record: Mapping[str, Any],
    *,
    category_present: bool,
    gt_boxes_xyxy: np.ndarray | list[list[float]],
    ignored_gt_boxes_xyxy: np.ndarray | list[list[float]] | None = None,
    match_iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Attach binary labels through one-to-one 2D geometry assignment.

    A valid Hungarian match is positive.  A valid unmatched prediction is
    negative unless it overlaps an ignored region, in which case it is removed
    from targetness evaluation.  A positive GT match takes precedence over
    ignore overlap, mirroring the training criterion's shared-assignment
    semantics.
    """

    if not 0.0 <= float(match_iou_threshold) <= 1.0:
        raise ValueError("match_iou_threshold must be in [0,1]")
    output = dict(record)
    decisions = [dict(item) for item in record.get("raw_query_decisions") or ()]
    output["raw_query_decisions"] = decisions
    output["category_present"] = bool(category_present)

    candidate_indices: list[int] = []
    predicted_boxes: list[list[float]] = []
    for index, decision in enumerate(decisions):
        if not bool(decision.get("valid", True)):
            continue
        box = np.asarray(
            decision.get("box2d_xyxy_pixel", ()), dtype=np.float64
        ).reshape(-1)
        if (
            box.size != 4
            or not np.isfinite(box).all()
            or box[2] <= box[0]
            or box[3] <= box[1]
        ):
            continue
        candidate_indices.append(index)
        predicted_boxes.append(box.tolist())
    if not candidate_indices:
        return output

    predicted = np.asarray(predicted_boxes, dtype=np.float64)
    ground_truth = np.asarray(gt_boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    ignored_ground_truth = np.asarray(
        () if ignored_gt_boxes_xyxy is None else ignored_gt_boxes_xyxy,
        dtype=np.float64,
    ).reshape(-1, 4)

    matched_prediction_rows: set[int] = set()
    if category_present and ground_truth.size:
        iou = _pairwise_xyxy_iou(predicted, ground_truth)
        prediction_rows, target_rows = linear_sum_assignment(-iou)
        for prediction_row, target_row in zip(
            prediction_rows.tolist(), target_rows.tolist()
        ):
            if float(iou[prediction_row, target_row]) >= float(match_iou_threshold):
                matched_prediction_rows.add(prediction_row)

    ignored_prediction_rows: set[int] = set()
    if ignored_ground_truth.size:
        ignored_iou = _pairwise_xyxy_iou(predicted, ignored_ground_truth)
        ignored_prediction_rows = set(
            np.flatnonzero(
                np.max(ignored_iou, axis=1) >= float(match_iou_threshold)
            ).tolist()
        )

    for prediction_row, decision_index in enumerate(candidate_indices):
        decision = decisions[decision_index]
        decision.pop("targetness_evaluation_ignored", None)
        if prediction_row in matched_prediction_rows:
            decision["expected_targetness"] = True
        elif prediction_row in ignored_prediction_rows:
            decision.pop("expected_targetness", None)
            decision["targetness_evaluation_ignored"] = True
        else:
            decision["expected_targetness"] = False
    return output


def _pairwise_xyxy_iou(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    top_left = np.maximum(left[:, None, :2], right[None, :, :2])
    bottom_right = np.minimum(left[:, None, 2:], right[None, :, 2:])
    intersection_wh = np.maximum(bottom_right - top_left, 0.0)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    left_area = np.maximum(left[:, 2] - left[:, 0], 0.0) * np.maximum(
        left[:, 3] - left[:, 1], 0.0
    )
    right_area = np.maximum(right[:, 2] - right[:, 0], 0.0) * np.maximum(
        right[:, 3] - right[:, 1], 0.0
    )
    union = left_area[:, None] + right_area[None, :] - intersection
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0.0,
    )


@dataclass
class _CalibrationAccumulator:
    bins: int
    count: int = 0
    brier_sum: float = 0.0
    bin_counts: list[int] = field(init=False)
    bin_label_sums: list[float] = field(init=False)
    bin_probability_sums: list[float] = field(init=False)

    def __post_init__(self) -> None:
        if int(self.bins) <= 0:
            raise ValueError("calibration_bins must be positive")
        self.bins = int(self.bins)
        self.bin_counts = [0] * self.bins
        self.bin_label_sums = [0.0] * self.bins
        self.bin_probability_sums = [0.0] * self.bins

    def update(self, *, label: bool, probability: float) -> None:
        probability = min(max(float(probability), 0.0), 1.0)
        index = min(int(probability * self.bins), self.bins - 1)
        self.count += 1
        self.brier_sum += (probability - float(label)) ** 2
        self.bin_counts[index] += 1
        self.bin_label_sums[index] += float(label)
        self.bin_probability_sums[index] += probability

    def summarize(self) -> dict[str, Any]:
        if not self.count:
            return {"count": 0, "brier_score": None, "ece": None}
        ece = 0.0
        for count, label_sum, probability_sum in zip(
            self.bin_counts,
            self.bin_label_sums,
            self.bin_probability_sums,
        ):
            if count:
                ece += count / self.count * abs(
                    label_sum / count - probability_sum / count
                )
        return {
            "count": self.count,
            "brier_score": self.brier_sum / self.count,
            "ece": ece,
        }


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return float(numerator) / float(denominator) if denominator else None


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


__all__ = [
    "evaluate_targetness_prediction_file",
    "evaluate_targetness_records",
    "label_targetness_record_from_geometry",
]
