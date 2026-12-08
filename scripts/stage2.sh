#!/usr/bin/env bash
# WorldGround3D stage 2: fine-tune a stage-1 sidecar.
#
# Usage:
#   bash scripts/stage2.sh [RECIPE_OR_META] [RUN_DIR] [SIDECAR_DIR] [-- extra train.py args]
#
# Examples:
#   bash scripts/stage2.sh stage2 runs/stage2 /path/to/sidecar
#   WORLDGROUND3D_TRAINING_META=/path/to/data/data_3d/posttrain/annotations.json WORLDGROUND3D_SIDECAR=/path/to/sidecar \
#     RUN_DIR=runs/stage2 bash scripts/stage2.sh
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ $# -gt 0 && "$1" != --* ]]; then
  if [[ -f "$1" ]]; then
    WORLDGROUND3D_TRAINING_META="$(realpath -s -- "$1")"
    export WORLDGROUND3D_TRAINING_META
  else
    unset WORLDGROUND3D_TRAINING_META
    export RECIPE="$1"
  fi
  shift
fi
if [[ $# -gt 0 && "$1" != --* ]]; then
  export RUN_DIR="$1"
  shift
fi
if [[ $# -gt 0 && "$1" != --* ]]; then
  export WORLDGROUND3D_SIDECAR="$1"
  shift
fi

: "${WORLDGROUND3D_SIDECAR:?Set WORLDGROUND3D_SIDECAR or pass SIDECAR_DIR as the 3rd argument}"
export RECIPE="${RECIPE:-stage2}"
source "$repo/scripts/env.sh"
cd "$repo"
export TRAIN_CONFIG="$repo/configs/stage2.py"
export NODE_RANK="${NODE_RANK:-${SLURM_NODEID:-0}}"
exec bash "$repo/scripts/worker.sh" "$@"
