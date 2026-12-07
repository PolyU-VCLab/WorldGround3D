#!/usr/bin/env bash
# WorldGround3D stage 1: train from the pinned Qwen backbone on a multi-task recipe.
#
# Usage:
#   bash scripts/stage1.sh [RECIPE] [RUN_DIR] [MODEL_CONFIG] [-- extra train.py args]
#
# Examples:
#   bash scripts/stage1.sh main runs/main worldground3d
#   bash scripts/stage1.sh ablation runs/ablation
#   RECIPE=ablation MIN_LR_RATIO=0.01 bash scripts/stage1.sh
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ $# -gt 0 && "$1" != --* ]]; then
  if [[ -f "$1" ]]; then
    export WORLDGROUND3D_TRAINING_META="$1"
  else
    export RECIPE="$1"
  fi
  shift
fi
if [[ $# -gt 0 && "$1" != --* ]]; then
  export RUN_DIR="$1"
  shift
fi
if [[ $# -gt 0 && "$1" != --* ]]; then
  export MODEL_CONFIG="$1"
  shift
fi

source "$repo/scripts/env.sh"
cd "$repo"
export TRAIN_CONFIG="${TRAIN_CONFIG:-$repo/configs/stage1.py}"
export NODE_RANK="${NODE_RANK:-${SLURM_NODEID:-0}}"
exec bash "$repo/scripts/worker.sh" "$@"
