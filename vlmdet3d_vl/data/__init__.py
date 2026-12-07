"""Data package exports.

Keep this module light so utility submodules can be imported without pulling in
the full distributed training stack.
"""

__all__ = [
    "WorldGround3DBatch",
    "WorldGround3DCollator",
    "WorldGround3DSample",
    "WorldGround3DTrainingCollator",
    "WorldGround3DBatchSampler",
    "build_train_loader_with_data_type",
    "collate_worldground3d_samples",
    "get_train_state",
    "prepare_qwen35_processor_inputs",
    "slice_qwen35_processor_batch",
]


def __getattr__(name):
    if name == "WorldGround3DBatchSampler":
        from .worldground3d_sampler import WorldGround3DBatchSampler

        return WorldGround3DBatchSampler
    if name in {
        "WorldGround3DBatch",
        "WorldGround3DCollator",
        "WorldGround3DSample",
        "WorldGround3DTrainingCollator",
        "collate_worldground3d_samples",
        "prepare_qwen35_processor_inputs",
        "slice_qwen35_processor_batch",
    }:
        from . import worldground3d_inputs

        return getattr(worldground3d_inputs, name)
    if name == "build_train_loader_with_data_type":
        from .build_dataloader import build_train_loader_with_data_type

        return build_train_loader_with_data_type
    if name == "get_train_state":
        from .multimodal_train_state import get_train_state

        return get_train_state
    raise AttributeError(name)
