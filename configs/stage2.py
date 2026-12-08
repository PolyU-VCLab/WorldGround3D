# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""WorldGround3D stage 2: fine-tune a stage-1 sidecar.

Requires ``WORLDGROUND3D_SIDECAR`` pointing to an exported sidecar directory.
The default recipe is ``stage2``. Use ``WORLDGROUND3D_TRAINING_META`` or
``RECIPE`` to select another recipe or pass the frozen annotations directly.
"""

from __future__ import annotations

import os
from pathlib import Path
import runpy


_SIDECAR_RAW = os.environ.get("WORLDGROUND3D_SIDECAR", "").strip()
if not _SIDECAR_RAW:
    raise ValueError(
        "configs/stage2.py requires WORLDGROUND3D_SIDECAR pointing to a "
        "stage-1 WorldGround3D sidecar directory"
    )
_SIDECAR_DIR = Path(_SIDECAR_RAW).expanduser().resolve()
_SIDECAR_CFG_PATH = _SIDECAR_DIR / "worldground3d_config.json"
if not _SIDECAR_CFG_PATH.is_file():
    raise FileNotFoundError(f"missing sidecar model config: {_SIDECAR_CFG_PATH}")

_BASE = runpy.run_path(
    str(Path(__file__).with_name("base.py")),
    init_globals={"STAGE_DEFAULTS": {"RECIPE": "stage2", "LR": 2e-6, "MIN_LR_RATIO": 0.1, "WARMUP_STEPS": 100,
                                  "MODEL_CONFIG": str(_SIDECAR_CFG_PATH)}},
)
globals().update({k: v for k, v in _BASE.items() if not k.startswith("__")})
del _BASE

model["sidecar_path"] = str(_SIDECAR_DIR)
if os.environ.get("LOAD_CKPT_FOLDER"):
    raise ValueError(
        "configs/stage2.py initializes from WORLDGROUND3D_SIDECAR; "
        "unset LOAD_CKPT_FOLDER for a fresh stage-2 run"
    )

if RECIPE_META.get("_frozen") and os.environ.get("CACHE_DECODED_RECORD") is not None:
    from vlmdet3d.utils.config_helpers import env_bool

    data["dataset_builder_kwargs"]["cache_decoded_record"] = env_bool("CACHE_DECODED_RECORD", False)

print(
    f"WorldGround3D stage2: sidecar={_SIDECAR_DIR}, "
    f"recipe={RECIPE_PATH} (frozen={bool(RECIPE_META.get('_frozen'))}), "
    f"rows={GROUNDVERSE_TRAIN_ROWS}, world={DATA_WORLD_SIZE}, "
    f"global_batch={GLOBAL_BATCH_ROWS}, total_steps={TOTAL_STEPS}, "
    f"lr={LEARNING_RATE}, min_lr_ratio={min_lr_ratio}",
    flush=True,
)
