"""WorldGround3D public API.

Keep this package light so config/schema utilities can be imported without
pulling in PyTorch or the full training stack.
"""

from .config import (
    FrozenBackboneSpec,
    QWEN35_MODEL_PRESETS,
    WorldGround3DConfig,
    build_target_layer_ids,
)

__all__ = [
    "FrozenBackboneSpec",
    "DETRQueryBatch",
    "DETRQueryBuilder",
    "WorldGround3DDetector",
    "WorldGround3DHiddenFusion",
    "Direct3DDetectionHead",
    "DirectDETRDecoderLayer",
    "DirectDetectorOutput",
    "FrozenQwen35Adapter",
    "FrozenQwen35Output",
    "QWEN35_MODEL_PRESETS",
    "WorldGround3DConfig",
    "WorldGround3DForTraining",
    "build_target_layer_ids",
    "evaluate_targetness_prediction_file",
    "evaluate_targetness_records",
    "label_targetness_record_from_geometry",
    "load_worldground3d_for_inference",
    "predict_worldground3d",
    "serialize_worldground3d_predictions",
]

_LAZY_EXPORTS = {
    "load_worldground3d_for_inference": ".inference",
    "predict_worldground3d": ".inference",
    "serialize_worldground3d_predictions": ".inference",
    "evaluate_targetness_prediction_file": ".evaluation",
    "evaluate_targetness_records": ".evaluation",
    "label_targetness_record_from_geometry": ".evaluation",
    "DETRQueryBatch": ".detr_queries",
    "DETRQueryBuilder": ".detr_queries",
    "WorldGround3DDetector": ".direct_detector",
    "WorldGround3DHiddenFusion": ".direct_detector",
    "Direct3DDetectionHead": ".direct_detector",
    "DirectDETRDecoderLayer": ".direct_detector",
    "DirectDetectorOutput": ".direct_detector",
    "WorldGround3DForTraining": ".modeling",
    "FrozenQwen35Adapter": ".qwen_adapter",
    "FrozenQwen35Output": ".qwen_adapter",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        import importlib

        module = importlib.import_module(module_name, __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
