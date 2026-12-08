#!/usr/bin/env bash
# Submit stage 1 (default) or stage 2 to the cluster: STAGE=1|2 bash scripts/submit_stage.sh
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
case "${STAGE:-1}" in
  1) export WARMUP_STEPS="${WARMUP_STEPS:-500}" ;;
  2) export RECIPE="${RECIPE:-stage2}" ;;
  *) echo "STAGE must be 1 or 2" >&2; exit 2 ;;
esac
export TRAIN_CONFIG="${TRAIN_CONFIG:-$repo/configs/stage${STAGE:-1}.py}"
source "$repo/scripts/env.sh"
export TRAIN_LAUNCH_SCRIPT="$repo/scripts/stage1.sh"
export PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python}" PYTHON_IN_CONTAINER=1
export REQUIRE_FRESH_RUN="${REQUIRE_FRESH_RUN:-1}" ENABLE_AUTORESUME=1
export TMUX_SESSION="${TMUX_SESSION:-worldground3d-stage${STAGE:-1}}"
exec bash "$repo/scripts/submit_cluster.sh" --partition "${PARTITION:-interactive}" \
  --qos "${QOS:-normal}" --notimestamp --workdir "$repo" --mounts "${MOUNTS:-/lustre:/lustre}" "$@"
