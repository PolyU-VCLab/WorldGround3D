"""Validated compact prediction records shared by HF evaluation runners."""
from __future__ import annotations
import math
from typing import Any, Mapping, Sequence
import numpy as np

def _compact_ap_record(
    query: Mapping[str, Any],
    serialized: Mapping[str, Any],
) -> dict[str, Any]:
    predictions = []
    for source in serialized.get("geometry_predictions") or ():
        score = _finite_scalar(source.get("score"), name="score")
        box2d = _finite_vector(
            source.get("box2d_xyxy_pixel"), 4, name="box2d_xyxy_pixel"
        )
        center = _finite_vector(source.get("center_cam"), 3, name="center_cam")
        dimensions = _finite_vector(
            source.get("dimensions"), 3, name="dimensions"
        )
        if not 0.0 <= score <= 1.0:
            raise ValueError("prediction score must be in [0,1]")
        if center[2] <= 0.0:
            raise ValueError("prediction center_cam depth must be positive")
        if any(value <= 0.0 for value in dimensions):
            raise ValueError("prediction dimensions must be positive")
        prediction = {
            "score": score,
            "score3d": score,
            "box2d_xyxy_pixel": box2d,
            "center_cam": center,
            "dimensions": dimensions,
            "rotation_sincos": _finite_vector(
                source.get("rotation_sincos"), 6, name="rotation_sincos"
            ),
        }
        predictions.append(prediction)
    record = {
        "index": int(query["index"]),
        "sub_dataset": str(query["sub_dataset"]),
        "image_id": str(query["image_id"]),
        "category": str(query["category"]),
        "geometry_predictions": predictions,
    }
    _validate_compact_record(record)
    return record

def _finite_scalar(value: Any, *, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"prediction {name} must be numeric") from error
    if not math.isfinite(number):
        raise ValueError(f"prediction {name} must be finite")
    return number

def _finite_vector(value: Any, length: int, *, name: str) -> list[float]:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != length or not np.isfinite(array).all():
        raise ValueError(f"prediction {name} must contain {length} finite values")
    return [float(item) for item in array.tolist()]

def _validate_compact_record(record: Any) -> None:
    if not isinstance(record, Mapping):
        raise TypeError("prediction record must be an object")
    for name in ("index", "sub_dataset", "image_id", "category", "geometry_predictions"):
        if name not in record:
            raise ValueError(f"prediction record is missing {name}")
    if isinstance(record["index"], bool) or not isinstance(record["index"], int):
        raise TypeError("prediction index must be an integer")
    predictions = record["geometry_predictions"]
    if isinstance(predictions, (str, bytes, Mapping)) or not isinstance(
        predictions, Sequence
    ):
        raise TypeError("geometry_predictions must be a list")
    for prediction in predictions:
        if not isinstance(prediction, Mapping):
            raise TypeError("every geometry prediction must be an object")
        score = _finite_scalar(prediction.get("score"), name="score")
        score3d = _finite_scalar(prediction.get("score3d"), name="score3d")
        if not 0.0 <= score <= 1.0:
            raise ValueError("prediction score must be in [0,1]")
        if score3d != score:
            raise ValueError("prediction score3d must equal the text score")
        _finite_vector(prediction.get("box2d_xyxy_pixel"), 4, name="box2d_xyxy_pixel")
        center = _finite_vector(prediction.get("center_cam"), 3, name="center_cam")
        dimensions = _finite_vector(
            prediction.get("dimensions"), 3, name="dimensions"
        )
        if center[2] <= 0.0:
            raise ValueError("prediction center_cam depth must be positive")
        if any(value <= 0.0 for value in dimensions):
            raise ValueError("prediction dimensions must be positive")
        _finite_vector(prediction.get("rotation_sincos"), 6, name="rotation_sincos")
