# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""WorldGround3D stage 1: train from the pinned Qwen backbone.

Select the model preset via ``MODEL_CONFIG`` (default: ``worldground3d``,
see ``configs/models/*.json``) and the data recipe via
``WORLDGROUND3D_TRAINING_META`` or ``RECIPE`` (default: ``main``, or
``ablation``, or any recipe path).
"""

from __future__ import annotations

from pathlib import Path
import runpy


_BASE = runpy.run_path(str(Path(__file__).with_name("base.py")))
globals().update({k: v for k, v in _BASE.items() if not k.startswith("__")})
del _BASE

if model["worldground3d_config"].get("use_query_surface_xyz") and not model[
    "worldground3d_config"
].get("query_surface_xyz_recipe_sha256"):
    model["worldground3d_config"]["query_surface_xyz_recipe_sha256"] = RECIPE_META["_sha256"]

print(
    f"WorldGround3D stage1: preset={MODEL_CONFIG_PATH.stem}, "
    f"recipe={RECIPE_PATH}, rows={GROUNDVERSE_TRAIN_ROWS}, "
    f"world={DATA_WORLD_SIZE}, global_batch={GLOBAL_BATCH_ROWS}, "
    f"total_steps={TOTAL_STEPS}, lr={LEARNING_RATE}, min_lr_ratio={min_lr_ratio}, "
    f"virtual_focal={model['worldground3d_config']['virtual_focal']}, "
    f"surface_weight={model['worldground3d_config']['query_surface_xyz_weight']}, "
    f"decoder_self_attention_fp32={model['worldground3d_config'].get('decoder_self_attention_fp32', False)}",
    flush=True,
)
