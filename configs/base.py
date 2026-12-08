# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Shared training runtime configuration for WorldGround3D.

The editable defaults are grouped at the top. Each ``_env(NAME, default)``
can be overridden by the environment variable ``NAME`` (empty means unset);
stage configs may replace defaults through ``STAGE_DEFAULTS``. Model
architecture and loss weights live in ``configs/models/<MODEL_CONFIG>.json``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from vlmdet3d_vl.data.frozen_records import resolve_indexed_path
from vlmdet3d_vl.data.multiformat_recipe import read_recipe, recipe_size
from vlmdet3d_vl.data.rgb_intrinsics_resize import (
    WORLDGROUND3D_PIXEL_BUDGET,
    WORLDGROUND3D_MAX_PIXELS,
    WORLDGROUND3D_MIN_PIXELS,
    WORLDGROUND3D_RESIZE_FACTOR,
)
from vlmdet3d_vl.model.worldground3d.config import WorldGround3DConfig

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STAGE_DEFAULTS = globals().get("STAGE_DEFAULTS", {})


def _flag(raw: str) -> bool:
    return raw.lower() in ("1", "true", "yes", "y", "on")


def _env(name, default=None, cast=str):
    raw = os.environ.get(name, "").strip()
    return cast(raw) if raw else _STAGE_DEFAULTS.get(name, default)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _resolve(spec: str, presets: Path) -> Path:
    """Preset name under ``presets``, repo-relative path, or any path."""
    preset = presets / (spec if spec.endswith(".json") else f"{spec}.json")
    if preset.is_file():
        return resolve_indexed_path(preset)
    path = Path(spec).expanduser()
    if not path.is_absolute() and (_REPO_ROOT / path).exists():
        return resolve_indexed_path(_REPO_ROOT / path)
    return resolve_indexed_path(path)


# =============================================================================
# Editable defaults
# =============================================================================
# Run, data and schedule.
JOB_NAME = _env("JOB_NAME", "training")
RECIPE_PATH = _resolve(_env("WORLDGROUND3D_TRAINING_META", _env("RECIPE", "main")), _REPO_ROOT / "recipes")
RECIPE_META = read_recipe(RECIPE_PATH)
if RECIPE_META.get("sampling_mode") == "frozen":
    _training = RECIPE_META.get("training", {})
    for _field, _setting in (("learning_rate", "LR"), ("min_lr_ratio", "MIN_LR_RATIO"), ("warmup_steps", "WARMUP_STEPS")):
        if _field in _training:
            _STAGE_DEFAULTS[_setting] = _training[_field]
MODEL_CONFIG_PATH = _resolve(_env("MODEL_CONFIG", "worldground3d"), _REPO_ROOT / "configs" / "models")
DATA_ROOT = Path(_env("GROUNDING_TRAINING_DATA_ROOT", str(_REPO_ROOT / "data" / "data_3d"))).expanduser()
RUN_DIR = Path(_env("RUN_DIR", str(_REPO_ROOT / "runs" / JOB_NAME)))
NUM_EPOCHS = _env("WORLDGROUND3D_NUM_EPOCHS", 1, int)
MICRO_BSZ = _env("MICRO_BSZ", 16, int)
GRADIENT_ACCUMULATION = _env("GRADIENT_ACCUMULATION", 1, int)
DATA_WORLD_SIZE = _env("WORLD_SIZE", _env("SLURM_NPROCS", _env("SLURM_NTASKS", 1, int), int), int)
SEQ_LEN = _env("SEQ_LEN", 16_384, int)
GROUNDVERSE_MAX_SAMPLES = _env("GROUNDVERSE_MAX_SAMPLES", 0, int)   # >0 truncates the recipe
_TOTAL_STEPS = _env("WORLDGROUND3D_TOTAL_STEPS", 0, int)            # >0 overrides epochs
_BENCHMARK_STEPS = _env("WORLDGROUND3D_BENCHMARK_TOTAL_STEPS", 0, int)  # >0 overrides both

# Image / camera preprocessing (1024x1024 wilddet3d_square only).
TRAIN_RESIZE_SCALE_MIN = _env("WORLDGROUND3D_RESIZE_SCALE_MIN", 0.75, float)
TRAIN_RESIZE_SCALE_MAX = _env("WORLDGROUND3D_RESIZE_SCALE_MAX", 1.25, float)
TRAIN_ASPECT_RATIO_MIN = _env("WORLDGROUND3D_ASPECT_RATIO_MIN", 0.5, float)
TRAIN_ASPECT_RATIO_MAX = _env("WORLDGROUND3D_ASPECT_RATIO_MAX", 2.0, float)
INPUT_INTRINSICS_KEEP_PROB = _env("WORLDGROUND3D_INTRINSICS_KEEP_PROB", 0.8, float)
TRAIN_AUGMENTATION_POLICY = _env("WORLDGROUND3D_AUGMENTATION_POLICY", "wilddet3d_square")
TRAIN_PIXEL_BUDGET = _env("WORLDGROUND3D_PIXEL_BUDGET", WORLDGROUND3D_PIXEL_BUDGET, int)
TRAIN_MIN_PIXELS = _env("MIN_PIXELS", WORLDGROUND3D_MIN_PIXELS, int)
TRAIN_MAX_PIXELS = _env("MAX_PIXELS", WORLDGROUND3D_MAX_PIXELS, int)

# Optimizer and LR schedule (warmup defaults to min(500, 1% of steps)).
LEARNING_RATE = _env("LR", 2e-4, float)
min_lr_ratio = _env("MIN_LR_RATIO", 0.01, float)
WEIGHT_DECAY = _env("WEIGHT_DECAY", 0.01, float)

# Checkpointing.
LOAD_CKPT_FOLDER = _env("LOAD_CKPT_FOLDER")
CHECKPOINT_EVERY = _env("CHECKPOINT_EVERY", 100, int)
SNAPSHOT_EVERY = _env("SNAPSHOT_EVERY", 0, int)
WORLDGROUND3D_SIDECAR_EVERY = _env("WORLDGROUND3D_SIDECAR_EVERY", 0, int)

# Model preset keys that can be overridden from the environment.
_MODEL_ENV = {
    "QWEN_MODEL_ID": ("qwen_model_id", str),
    "QWEN_REVISION": ("qwen_revision", str),
    "QWEN_TRAINABLE": ("qwen_trainable", _flag),
    "QWEN_LORA_RANK": ("qwen_lora_rank", int),
    "QWEN_LORA_ALPHA": ("qwen_lora_alpha", float),
    "QWEN_LORA_DROPOUT": ("qwen_lora_dropout", float),
    "QWEN_GRADIENT_CHECKPOINTING": ("qwen_gradient_checkpointing", _flag),
    "QWEN_ONLINE_PACKING": ("qwen_online_packing", _flag),
    "USE_LIGER_KERNEL": ("qwen_use_liger_kernel", _flag),
    "WORLDGROUND3D_ACTIVATION_CHECKPOINTING": ("use_activation_checkpointing", _flag),
    "WORLDGROUND3D_DECODER_SELF_ATTENTION_FP32": ("decoder_self_attention_fp32", _flag),
    "WORLDGROUND3D_DECODER_SELF_ATTENTION_BACKEND": ("decoder_self_attention_backend", str),
    "WORLDGROUND3D_DECODER_CROSS_ATTENTION_BACKEND": ("decoder_cross_attention_backend", str),
}

# =============================================================================
# Derived values and validation
# =============================================================================
GROUNDVERSE_TRAIN_ROWS = recipe_size(RECIPE_META)
_rows = _env("GROUNDVERSE_TRAIN_ROWS", GROUNDVERSE_TRAIN_ROWS, int)
_check(_rows == GROUNDVERSE_TRAIN_ROWS, "GROUNDVERSE_TRAIN_ROWS does not match recipe rows: "
       f"configured={_rows}, indexed={GROUNDVERSE_TRAIN_ROWS}")
if GROUNDVERSE_MAX_SAMPLES > 0:
    GROUNDVERSE_TRAIN_ROWS = min(GROUNDVERSE_TRAIN_ROWS, GROUNDVERSE_MAX_SAMPLES)

_check(NUM_EPOCHS > 0, "WORLDGROUND3D_NUM_EPOCHS must be positive")
_check(min(GROUNDVERSE_TRAIN_ROWS, MICRO_BSZ, GRADIENT_ACCUMULATION, DATA_WORLD_SIZE) > 0,
       "dataset rows, batch dimensions, and data world size must be positive")
GLOBAL_BATCH_ROWS = MICRO_BSZ * GRADIENT_ACCUMULATION * DATA_WORLD_SIZE
_steps_per_epoch = GROUNDVERSE_TRAIN_ROWS // GLOBAL_BATCH_ROWS
_check(_steps_per_epoch > 0, f"Recipe has {GROUNDVERSE_TRAIN_ROWS} rows but global batch is {GLOBAL_BATCH_ROWS}")
_check(min(_TOTAL_STEPS, _BENCHMARK_STEPS) >= 0, "explicit total steps must be non-negative")
TOTAL_STEPS = _BENCHMARK_STEPS or _TOTAL_STEPS or _steps_per_epoch * NUM_EPOCHS
WARMUP_STEPS = _env("WARMUP_STEPS", min(500, max(1, TOTAL_STEPS // 100)), int)
_check(0 <= WARMUP_STEPS <= TOTAL_STEPS, "WARMUP_STEPS must be between zero and TOTAL_STEPS")

_check(_env("WORLDGROUND3D_RESIZE_CANVAS", 1024, int) == 1024, "Only 1024x1024 is supported")
_check(TRAIN_AUGMENTATION_POLICY == "wilddet3d_square", "unsupported WORLDGROUND3D_AUGMENTATION_POLICY")
_check(TRAIN_PIXEL_BUDGET == 1024 * 1024, "WORLDGROUND3D_PIXEL_BUDGET must be 1024*1024")
_check(0.0 < TRAIN_RESIZE_SCALE_MIN <= TRAIN_RESIZE_SCALE_MAX, "resize scale range must be positive and ordered")
_check(0.0 < TRAIN_ASPECT_RATIO_MIN <= TRAIN_ASPECT_RATIO_MAX, "aspect ratio range must be positive and ordered")
_check(0.0 <= INPUT_INTRINSICS_KEEP_PROB <= 1.0, "WORLDGROUND3D_INTRINSICS_KEEP_PROB must be in [0,1]")
_check(0 < TRAIN_MIN_PIXELS <= TRAIN_MAX_PIXELS, "MIN_PIXELS/MAX_PIXELS must be positive and ordered")
_check(CHECKPOINT_EVERY > 0, "CHECKPOINT_EVERY must be positive")
_check(min(SNAPSHOT_EVERY, WORLDGROUND3D_SIDECAR_EVERY) >= 0,
       "SNAPSHOT_EVERY and WORLDGROUND3D_SIDECAR_EVERY must be non-negative")

_WORLDGROUND3D_CFG = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
_check(isinstance(_WORLDGROUND3D_CFG, dict), f"MODEL_CONFIG must be a JSON object: {MODEL_CONFIG_PATH}")
for _name, (_key, _cast) in _MODEL_ENV.items():
    if os.environ.get(_name, "").strip():
        _WORLDGROUND3D_CFG[_key] = _env(_name, cast=_cast)
# Resolve the processor and checkpoint source against the same config as the model.
_backbone_config_path = MODEL_CONFIG_PATH
_backbone_id = _WORLDGROUND3D_CFG["qwen_model_id"]
_sidecar = _env("WORLDGROUND3D_SIDECAR")
if _sidecar:
    _backbone_config_path = Path(_sidecar).expanduser().resolve() / "worldground3d_config.json"
    _backbone_id = json.loads(_backbone_config_path.read_text(encoding="utf-8"))["qwen_model_id"]
if _backbone_id == "./backbone":
    _WORLDGROUND3D_CFG["qwen_model_id"] = str(_backbone_config_path.parent / "backbone")
WorldGround3DConfig.from_dict(_WORLDGROUND3D_CFG)
QWEN_MODEL_ID = _WORLDGROUND3D_CFG["qwen_model_id"]
QWEN_REVISION = _WORLDGROUND3D_CFG.get("qwen_revision")

# =============================================================================
# Trainer sections
# =============================================================================
model_type = "WORLDGROUND3D"

data = dict(
    type="worldground3d",
    dataset_builder="vlmdet3d_vl.data.multiformat_worldground3d_dataset:build_multiformat_worldground3d_dataset",
    dataset_builder_kwargs=dict(
        meta_path=str(RECIPE_PATH),
        data_root=str(DATA_ROOT),
        qwen_model_id=QWEN_MODEL_ID,
        qwen_revision=QWEN_REVISION,
        max_length=SEQ_LEN,
        min_pixels=TRAIN_MIN_PIXELS,
        max_pixels=TRAIN_MAX_PIXELS,
        augmentation_policy=TRAIN_AUGMENTATION_POLICY,
        query_surface_xyz=bool(_WORLDGROUND3D_CFG.get("use_query_surface_xyz", False)),
    ),
    use_packed_dataset=False,
    use_packed_ds=False,
    seq_len=SEQ_LEN,
    micro_num=GRADIENT_ACCUMULATION,
    micro_bsz=MICRO_BSZ,
    gradient_accumulation=GRADIENT_ACCUMULATION,
    total_steps=TOTAL_STEPS,
    total_epochs=NUM_EPOCHS,
    shuffle=True,
    shuffle_block_size=_env("SHUFFLE_BLOCK_SIZE", 0, int),
    seed=_env("DATA_SEED", 42, int),
    resize_scale_min=TRAIN_RESIZE_SCALE_MIN,
    resize_scale_max=TRAIN_RESIZE_SCALE_MAX,
    augmentation_policy=TRAIN_AUGMENTATION_POLICY,
    pixel_budget=TRAIN_PIXEL_BUDGET,
    aspect_ratio_min=TRAIN_ASPECT_RATIO_MIN,
    aspect_ratio_max=TRAIN_ASPECT_RATIO_MAX,
    size_factor=WORLDGROUND3D_RESIZE_FACTOR,
    intrinsics_keep_prob=INPUT_INTRINSICS_KEEP_PROB,
    skip_batches="",
    rampup_batch_size="",
    train_folder=None,
    valid_folder=None,
    valid_every=0,
    num_workers=_env("NUM_WORKERS", 8, int),
    persistent_workers=True,
    prefetch_factor=_env("PREFETCH_FACTOR", 2, int),
    pin_memory=True,
    worker_fail_retry=0,
    empty_cache_and_diag_interval=_env("EMPTY_CACHE_DIAG_INTERVAL", 1000, int),
    diag_outlier_ratio=1.1,
)

model = dict(
    model_name_or_path=QWEN_MODEL_ID,
    qwen_model_id=QWEN_MODEL_ID,
    qwen_revision=QWEN_REVISION,
    dtype="torch.bfloat16",
    attn_implementation=_env("QWEN_ATTENTION_BACKEND", "flash_attention_2"),
    sidecar_path=_env("WORLDGROUND3D_SIDECAR"),
    checkpoint=1,
    num_chunks=1,
    parallel_output=False,
    use_flash_attn=True,
    pure_llm=False,
    worldground3d_config=_WORLDGROUND3D_CFG,
)

adam = dict(lr=LEARNING_RATE, adam_beta1=0.9, adam_beta2=0.95, adam_eps=1e-8, adam_beta2_c=0,
            weight_decay=WEIGHT_DECAY)
lr_scale = dict(qwen35_lr_scale=0.1, qwen_lora_lr_scale=1.0)
lr_scheduler_type = "cosine_with_min_lr"
lr_scheduler_offset = 0
lr_scheduler = dict(total_steps=TOTAL_STEPS, init_steps=WARMUP_STEPS, warmup_ratio=0.0, last_epoch=-1, eta_min=0.0)
beta2_scheduler = dict(init_beta2=adam["adam_beta2"], c=adam["adam_beta2_c"], cur_iter=-1)
grad_scaler = dict(fp16=dict(initial_scale=1, min_scale=1, growth_interval=1000), growth_factor=1,
                   backoff_factor=1, max_scale=1, hysteresis=2)
fail_fast_on_nan_grad = _env("FAIL_FAST_ON_NAN_GRAD", True, _flag)
hybrid_zero_optimizer = dict(overlap_sync_grad=True, overlap_sync_param=False, clip_grad_norm=1.0,
                             reduce_bucket_size=_env("REDUCE_BUCKET_SIZE", 32 * 1024 * 1024, int))
loss = dict()
averaged_model = dict(enable=False)

parallel = dict(
    zero1=dict(size=-1, fsdp=False),
    tensor=dict(size=1, mode="mtp"),
    pipeline=dict(size=1, interleaved_overlap=False, zero_bubble=False),
    weight=dict(size=1, overlap=False),
    expert=dict(size=1),
    expert_zero1=dict(size=1),
    expert_weight=dict(size=1, overlap=False),
    sequence_parallel=False,
)

ckpt = dict(
    enable_save_ckpt=_env("ENABLE_SAVE_CKPT", True, _flag),
    save_ckpt_folder=f"local:{RUN_DIR}",
    load_ckpt_folder=LOAD_CKPT_FOLDER,
    load_ckpt_info=dict(path=LOAD_CKPT_FOLDER, content=("all",), ckpt_type="internevo"),
    auto_resume=LOAD_CKPT_FOLDER is None,
    resume_ds=True,
    checkpoint_every=CHECKPOINT_EVERY,
    save_worldground3d_sidecar=True,
    worldground3d_sidecar_every=WORLDGROUND3D_SIDECAR_EVERY,
    oss_snapshot_freq=SNAPSHOT_EVERY,
    keep_ckpt_num=_env("KEEP_CKPT_NUM", 3, int),
    async_upload=False,
    async_upload_tmp_folder="/dev/shm/vlmdet3d_tmp_ckpt/",
)

monitor = dict(
    alert=dict(enable_feishu_alert=False, feishu_alert_address=None, light_monitor_address=None, alert_file_path=None),
    tensorboard=dict(queue_max_length=10, interval_step=5),
)
tensorboard = dict(queue_max_length=1)
enable_tb = True
tensorboard_folder = str(RUN_DIR / "tensorboard")
cudnn_benchmark = True
cudnn_deterministic = False
use_fp32_norm = False
MP_SPAWN = False
