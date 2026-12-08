#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
workspace_root="$(cd "${repo_root}/.." && pwd)"
cd "${repo_root}"

num_gpus="${NPROC_PER_NODE:-${SLURM_GPUS_ON_NODE:-${SUBMIT_GPUS:-8}}}"
nnodes="${NNODES:-${SLURM_NNODES:-${SLURM_JOB_NUM_NODES:-${SLURM_STEP_NUM_NODES:-${NUM_NODES:-1}}}}}"
node_rank="${NODE_RANK:-${SLURM_NODEID:-0}}"
python_bin="${PYTHON_BIN:-python}"
worldground3d_data_root="${WORLDGROUND3D_DATA_ROOT:-${repo_root}/data/omni3d_worldground3d}"
worldground3d_legacy_root="${GROUNDING3D_LEGACY_DATA_ROOT-}"
worldground3d_sources="${WORLDGROUND3D_SOURCES:-sunrgbd,nuscenes,kitti,arkitscenes,hypersim,objectron}"
worldground3d_splits="${WORLDGROUND3D_SPLITS:-train,val}"
train_config="${TRAIN_CONFIG:-configs/stage1.py}"
default_job_name="${train_config##*/}"
default_job_name="${default_job_name%.py}"
launch_dry_run="${LAUNCH_DRY_RUN:-0}"
job_name="${JOB_NAME:-${default_job_name}}"
run_dir="${RUN_DIR:-${repo_root}/runs/${job_name}}"
fatal_marker="${WORLDGROUND3D_FATAL_MARKER:-${run_dir}/NAN_GRAD_FATAL}"
autoresume_abort_dir="${WORLDGROUND3D_AUTORESUME_ABORT_DIR:-${SUBMIT_SAVE_ROOT:-}}"
export PYTHONPATH="${repo_root}${PYTHONPATH:+:${PYTHONPATH}}"
export WORLDGROUND3D_FATAL_MARKER="${fatal_marker}"

publish_autoresume_abort() {
  local job_id="${SLURM_JOB_ID:-${SLURM_JOBID:-}}"
  if [[ -z "${autoresume_abort_dir}" || ! "${job_id}" =~ ^[0-9]+$ ]]; then
    return 0
  fi

  # submit_job checks this exact sentinel immediately before requeueing an
  # uninstrumented-autoresume allocation.  Publishing it closes the narrow
  # race where a NaN arrives just after the pre-timeout autoresume request.
  local abort_file="${autoresume_abort_dir}/job-${job_id}-autoresume.ABORT-SUBMIT"
  if ! mkdir -p -- "${autoresume_abort_dir}" ||
    ! printf 'WORLDGROUND3D_FATAL_STOP job=%s marker=%s\n' "${job_id}" "${fatal_marker}" >"${abort_file}"
  then
    echo "WORLDGROUND3D_FATAL_STOP: failed to publish autoresume abort sentinel: ${abort_file}" >&2
    return 0
  fi
  echo "WORLDGROUND3D_FATAL_STOP: published autoresume abort sentinel: ${abort_file}" >&2
}

# Triton/FLA compile and autotune caches are not safe on the shared Lustre
# home under concurrent multi-node compilation. Keep one cache per node on
# node-local storage; all local ranks may safely share it.
cache_job_id="${SLURM_JOB_ID:-local}"
node_compile_cache="${WORLDGROUND3D_COMPILE_CACHE_DIR:-/tmp/worldground3d-${cache_job_id}-node${node_rank}}"
mkdir -p "${node_compile_cache}/triton" "${node_compile_cache}/torchinductor"
export TRITON_CACHE_DIR="${node_compile_cache}/triton"
export TORCHINDUCTOR_CACHE_DIR="${node_compile_cache}/torchinductor"

if [[ ! "${num_gpus}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NPROC_PER_NODE must be a positive integer, got: ${num_gpus}" >&2
  exit 2
fi
if [[ ! "${nnodes}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NNODES must be a positive integer, got: ${nnodes}" >&2
  exit 2
fi
if [[ ! "${node_rank}" =~ ^(0|[1-9][0-9]*)$ ]] || (( node_rank >= nnodes )); then
  echo "NODE_RANK must be in [0, NNODES), got: ${node_rank}/${nnodes}" >&2
  exit 2
fi
if [[ "${launch_dry_run}" != "0" && "${launch_dry_run}" != "1" ]]; then
  echo "LAUNCH_DRY_RUN must be 0 or 1, got: ${launch_dry_run}" >&2
  exit 2
fi
# A NaN-fatal run publishes this marker on shared storage.  Scheduler-created
# continuations inherit the same RUN_DIR and must stop before touching a GPU.
# The marker is deliberately never removed here; use a new RUN_DIR after the
# underlying numerical bug has been fixed.
if [[ -e "${fatal_marker}" && ! -f "${fatal_marker}" ]]; then
  echo "WORLDGROUND3D_FATAL_MARKER must be a regular file path: ${fatal_marker}" >&2
  exit 2
fi
if [[ -s "${fatal_marker}" ]]; then
  echo "WORLDGROUND3D_FATAL_STOP: launch blocked by fatal marker: ${fatal_marker}" >&2
  publish_autoresume_abort
  if [[ -r "${fatal_marker}" ]]; then
    cat -- "${fatal_marker}" >&2 || true
  else
    echo "fatal marker is not readable" >&2
  fi
  exit 0
fi
if [[ -z "${WORLDGROUND3D_TRAINING_META:-}" ]]; then
  recipe_spec="${RECIPE:-main}"
  if [[ -f "${repo_root}/recipes/${recipe_spec}.json" ]]; then
    export WORLDGROUND3D_TRAINING_META="${repo_root}/recipes/${recipe_spec}.json"
  else
    export WORLDGROUND3D_TRAINING_META="${recipe_spec}"
  fi
fi
"${python_bin}" - <<'PY'
import os
from vlmdet3d_vl.data.frozen_records import AnnotationStore
from vlmdet3d_vl.data.multiformat_recipe import package_root, read_recipe

recipe = read_recipe(os.environ["WORLDGROUND3D_TRAINING_META"])
root = package_root(recipe)
if recipe.get("sampling_mode") == "frozen":
    AnnotationStore.from_recipe(recipe, root)
PY
if [[ ! -r "${train_config}" ]]; then
  echo "training config is not readable: ${train_config}" >&2
  exit 2
fi
if ! command -v "${python_bin}" >/dev/null 2>&1; then
  echo "PYTHON_BIN is not executable or available in PATH: ${python_bin}" >&2
  exit 2
fi
if [[ "${launch_dry_run}" == "0" ]] && ! "${python_bin}" \
  tools/check_worldground3d_accelerators.py --min-gpus "${num_gpus}"
then
  exit 2
fi

export WORLDGROUND3D_DATA_ROOT="${worldground3d_data_root}"
export WORLDGROUND3D_SOURCES="${worldground3d_sources}"
export WORLDGROUND3D_SPLITS="${worldground3d_splits}"
export GROUNDING3D_DATA_ROOT="${worldground3d_data_root}"
export GROUNDING3D_LEGACY_DATA_ROOT="${worldground3d_legacy_root}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
# InternEvo's overlapped ZeRO hooks are designed around a single CUDA work
# queue, and avoiding NCCL record-stream tracking reduces allocator pressure.
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export TORCH_NCCL_AVOID_RECORD_STREAMS="${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}"
export NPROC_PER_NODE="${num_gpus}"
export NNODES="${nnodes}"
export NODE_RANK="${node_rank}"
export WORLD_SIZE="$((nnodes * num_gpus))"

launcher=(
  "${python_bin}" -m torch.distributed.run
)
if (( nnodes == 1 )); then
  launcher+=(
    --standalone
    --nproc-per-node="${num_gpus}"
  )
  rendezvous_summary="standalone"
else
  master_addr="${MASTER_ADDR:-}"
  if [[ -z "${master_addr}" ]]; then
    slurm_nodelist="${SLURM_STEP_NODELIST:-${SLURM_JOB_NODELIST:-}}"
    if [[ -n "${slurm_nodelist}" ]] && command -v scontrol >/dev/null 2>&1; then
      master_addr="$(scontrol show hostnames "${slurm_nodelist}" | sed -n '1p')"
    fi
  fi
  if [[ -z "${master_addr}" ]]; then
    echo "multi-node launch requires MASTER_ADDR or a resolvable Slurm node list" >&2
    exit 2
  fi
  case "${master_addr}" in
    localhost|127.*|::1|'[::1]')
      echo "multi-node MASTER_ADDR must not be loopback: ${master_addr}" >&2
      exit 2
      ;;
  esac

  master_port="${MASTER_PORT:-}"
  if [[ -z "${master_port}" && "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]; then
    master_port="$((20000 + 10#${SLURM_JOB_ID} % 10000))"
  fi
  if [[ ! "${master_port}" =~ ^[1-9][0-9]*$ ]] || (( master_port > 65535 )); then
    echo "multi-node MASTER_PORT must be an integer in [1, 65535], got: ${master_port:-unset}" >&2
    exit 2
  fi

  rdzv_id="${RDZV_ID:-${SLURM_JOB_ID:-}}"
  if [[ -z "${rdzv_id}" ]]; then
    echo "multi-node launch requires RDZV_ID or SLURM_JOB_ID" >&2
    exit 2
  fi
  export MASTER_ADDR="${master_addr}"
  export MASTER_PORT="${master_port}"
  export RDZV_ID="${rdzv_id}"
  launcher+=(
    --nnodes="${nnodes}"
    --nproc-per-node="${num_gpus}"
    --node-rank="${node_rank}"
    --rdzv-backend=static
    --rdzv-id="${rdzv_id}"
    --master-addr="${master_addr}"
    --master-port="${master_port}"
  )
  rendezvous_summary="${master_addr}:${master_port}/${rdzv_id}"
fi

command=(
  "${launcher[@]}"
  train.py
  --launcher torch
  --config "${train_config}"
  "$@"
)

echo "WorldGround3D launch: nodes=${nnodes} rank=${node_rank} gpus_per_node=${num_gpus} world_size=${WORLD_SIZE} rendezvous=${rendezvous_summary} fatal_marker=${fatal_marker}"
if [[ "${launch_dry_run}" == "1" ]]; then
  printf 'command='
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

set +e
"${command[@]}"
train_status=$?
set -e

# The rank that detects a non-finite gradient publishes the marker before
# torchrun tears down the worker group.  Treat that marker as a terminal run
# outcome, not a retryable infrastructure failure.  Other failures retain
# their original status and remain eligible for the configured retry policy.
if [[ -s "${fatal_marker}" ]]; then
  publish_autoresume_abort
  echo \
    "WORLDGROUND3D_FATAL_STOP: training wrote ${fatal_marker}; suppressing scheduler retry (train_exit=${train_status})" \
    >&2
  if [[ -r "${fatal_marker}" ]]; then
    cat -- "${fatal_marker}" >&2 || true
  fi
  exit 0
fi
exit "${train_status}"
