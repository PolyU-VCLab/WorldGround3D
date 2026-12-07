#!/usr/bin/env bash
# Shared defaults for WorldGround3D training and evaluation.
# Caller-provided environment variables always take precedence.
_worldground3d_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export GROUNDING_TRAINING_DATA_ROOT="${GROUNDING_TRAINING_DATA_ROOT:-$_worldground3d_root/data/data_3d}"
export RECIPE="${RECIPE:-main}"
# Each training stage selects its model config when MODEL_CONFIG is unset.
export TRAIN_CONFIG="${TRAIN_CONFIG:-$_worldground3d_root/configs/stage1.py}"
export RUN_DIR="${RUN_DIR:-$_worldground3d_root/runs/training}"
export PYTHONPATH="$_worldground3d_root/runtime/python:$_worldground3d_root${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$_worldground3d_root/.cache/huggingface}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WORLDGROUND3D_FLA_SAFE_CHUNK_O="${WORLDGROUND3D_FLA_SAFE_CHUNK_O:-1}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-1}"
export NNODES="${NNODES:-1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export MICRO_BSZ="${MICRO_BSZ:-16}"
export GRADIENT_ACCUMULATION="${GRADIENT_ACCUMULATION:-1}"
export ENABLE_SAVE_CKPT="${ENABLE_SAVE_CKPT:-1}"
export CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-100}"
export JOB_NAME="${JOB_NAME:-training}"
unset _worldground3d_root
