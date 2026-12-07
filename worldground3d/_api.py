"""Public exports and module names shared by the two inference entry points."""

import sys
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec


# These module names are also importable in the standalone Hugging Face package.
_MODULE_ALIASES = {
    f"{__package__}.boxes": "vlmdet3d_vl.worldground3d_geometry",
    f"{__package__}.data.inputs": "vlmdet3d_vl.data.worldground3d_inputs",
    f"{__package__}.data.transforms": "vlmdet3d_vl.data.rgb_intrinsics_resize",
}
for _name in (
    "config",
    "detr_queries",
    "direct_detector",
    "geometry.batched_cost",
    "geometry.box_coder",
    "geometry.config",
    "geometry.detection_head",
    "geometry.dn_utils",
    "geometry.losses",
    "geometry.matcher",
    "geometry.utils",
    "inference",
    "matching",
    "modeling",
    "query_surface_xyz",
    "qwen_adapter",
    "sidecar",
    "xyz_reductions",
):
    _MODULE_ALIASES[f"{__package__}.model.{_name}"] = f"vlmdet3d_vl.model.worldground3d.{_name}"


class _ModuleAliases(MetaPathFinder, Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in _MODULE_ALIASES:
            return ModuleSpec(fullname, self)
        return None

    def exec_module(self, module):
        # Reuse the module object so classes, registries and patches have one identity.
        sys.modules[module.__name__] = import_module(_MODULE_ALIASES[module.__name__])


# Let Python resolve regular modules first. Load a training module only on demand.
sys.meta_path.append(_ModuleAliases())


__all__ = ["ImageContext", "WorldGround3DPredictor", "draw_detections"]


def __getattr__(name: str):
    if name in {"ImageContext", "WorldGround3DPredictor"}:
        from . import predictor

        return getattr(predictor, name)
    if name == "draw_detections":
        from .visualize import draw_detections

        return draw_detections
    raise AttributeError(f"module 'worldground3d' has no attribute {name!r}")
