#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
workspace_root="$(cd "${repo_root}/.." && pwd)"
cd "${repo_root}"

submit_job_bin="${SUBMIT_JOB:?Set the cluster submit_job executable}"
image="${IMAGE:?Set the container image}"
python_bin="${PYTHON_BIN:-}"
python_in_container="${PYTHON_IN_CONTAINER:-0}"
nnodes="${NNODES:-2}"
gpus_per_node="${NPROC_PER_NODE:-8}"
micro_bsz="${MICRO_BSZ:-16}"
gradient_accumulation="${GRADIENT_ACCUMULATION:-2}"
train_config="${TRAIN_CONFIG:-configs/stage1.py}"
train_launch_script="${TRAIN_LAUNCH_SCRIPT:-scripts/stage1.sh}"
default_job_name="${train_config##*/}"
default_job_name="${default_job_name%.py}"
job_name="${JOB_NAME:-${default_job_name}}"
submit_name="${job_name// /_}"
submit_name="${submit_name//—/-}"
account="${ACCOUNT:?Set the cluster account}"
# Use the regular four-hour queue. Scheduler autoresume requests one continuation
# near the time limit; the next allocation resumes from the latest checkpoint.
duration_hours="${DURATION_HOURS:-4}"
# Program failures must preserve their first failure site.  Four-hour
# continuation is handled independently by --autoresume_uninstrumented, so
# retrying a deterministic NaN only creates a short-job chain that Slurm holds.
retries="${RETRIES:-0}"
enable_autoresume="${ENABLE_AUTORESUME:-1}"
require_fresh_run="${REQUIRE_FRESH_RUN:-1}"
checkpoint_every="${CHECKPOINT_EVERY:-}"
run_dir="${RUN_DIR:-${repo_root}/runs/${submit_name}}"
fatal_marker="${WORLDGROUND3D_FATAL_MARKER:-${run_dir}/NAN_GRAD_FATAL}"
debug_nonfinite_grads="${VLMDET3D_DEBUG_NONFINITE_GRADS:-1}"
log_root="${LOG_ROOT:-${run_dir}/submit_job}"
tmux_session="${TMUX_SESSION:-${submit_name}}"
tmux_log="${TMUX_LOG:-${log_root}/tmux_submit.log}"
job_id_file="${JOB_ID_FILE:-${log_root}/job_id.txt}"
submit_dry_run="${SUBMIT_DRY_RUN:-0}"

if [[ -z "${python_bin}" ]]; then
  echo "PYTHON_BIN must name the training Python interpreter" >&2
  exit 2
fi
if [[ "${python_in_container}" != "0" && "${python_in_container}" != "1" ]]; then
  echo "PYTHON_IN_CONTAINER must be 0 or 1" >&2
  exit 2
fi
if [[ "${python_in_container}" == "0" ]] && ! command -v "${python_bin}" >/dev/null 2>&1; then
  echo "PYTHON_BIN is not executable or available in PATH: ${python_bin}" >&2
  exit 2
fi
if ! command -v "${submit_job_bin}" >/dev/null 2>&1; then
  echo "submit_job is not executable or available in PATH: ${submit_job_bin}" >&2
  exit 2
fi
if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required to submit the monitored multi-node job" >&2
  exit 2
fi
if [[ ! -r "${image}" ]]; then
  echo "cluster image is not readable: ${image}" >&2
  exit 2
fi
if [[ ! -r "${train_config}" ]]; then
  echo "training config is not readable: ${train_config}" >&2
  exit 2
fi
if [[ ! -f "${train_launch_script}" || ! -r "${train_launch_script}" ]]; then
  echo "training launch script is not a readable file: ${train_launch_script}" >&2
  exit 2
fi
if [[ ! "${nnodes}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NNODES must be a positive integer, got: ${nnodes}" >&2
  exit 2
fi
if [[ ! "${gpus_per_node}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NPROC_PER_NODE must be a positive integer, got: ${gpus_per_node}" >&2
  exit 2
fi
if [[ ! "${micro_bsz}" =~ ^[1-9][0-9]*$ ]]; then
  echo "MICRO_BSZ must be a positive integer, got: ${micro_bsz}" >&2
  exit 2
fi
if [[ ! "${gradient_accumulation}" =~ ^[1-9][0-9]*$ ]]; then
  echo "GRADIENT_ACCUMULATION must be a positive integer, got: ${gradient_accumulation}" >&2
  exit 2
fi
if [[ -n "${checkpoint_every}" && ! "${checkpoint_every}" =~ ^[1-9][0-9]*$ ]]; then
  echo "CHECKPOINT_EVERY must be a positive integer, got: ${checkpoint_every}" >&2
  exit 2
fi
if [[ ! "${retries}" =~ ^[0-9]+$ ]]; then
  echo "RETRIES must be a non-negative integer, got: ${retries}" >&2
  exit 2
fi
if [[ ! "${duration_hours}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo "DURATION_HOURS must be a positive number, got: ${duration_hours}" >&2
  exit 2
fi
if [[ "${duration_hours}" =~ ^0+([.]0+)?$ ]]; then
  echo "DURATION_HOURS must be greater than zero" >&2
  exit 2
fi
if [[ ! "${tmux_session}" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "TMUX_SESSION may contain only letters, digits, dot, underscore, and dash" >&2
  exit 2
fi
job_name_pattern='^[A-Za-z0-9_. —-]+$'
if [[ ! "${job_name}" =~ ${job_name_pattern} ]]; then
  echo "JOB_NAME may contain only letters, digits, spaces, dot, underscore, dash, and em dash" >&2
  exit 2
fi
for name in enable_autoresume require_fresh_run; do
  if [[ "${!name}" != "0" && "${!name}" != "1" ]]; then
    echo "${name} must be 0 or 1, got: ${!name}" >&2
    exit 2
  fi
done
if [[ "${submit_dry_run}" != "0" && "${submit_dry_run}" != "1" ]]; then
  echo "SUBMIT_DRY_RUN must be 0 or 1, got: ${submit_dry_run}" >&2
  exit 2
fi
if [[ "${debug_nonfinite_grads}" != "0" && "${debug_nonfinite_grads}" != "1" ]]; then
  echo "VLMDET3D_DEBUG_NONFINITE_GRADS must be 0 or 1, got: ${debug_nonfinite_grads}" >&2
  exit 2
fi

if [[ "${require_fresh_run}" == "1" ]]; then
  if [[ -n "${LOAD_CKPT_FOLDER:-}" ]]; then
    echo "fresh runs cannot set LOAD_CKPT_FOLDER" >&2
    exit 2
  fi
  if [[ "$(basename "${train_config}")" != "stage2.py" && -n "${WORLDGROUND3D_SIDECAR:-}" ]]; then
    echo "stage-1 runs cannot set WORLDGROUND3D_SIDECAR (use STAGE=2 for stage 2)" >&2
    exit 2
  fi
  if [[ -d "${run_dir}" ]] && [[ -n "$(find "${run_dir}" -mindepth 1 -print -quit)" ]]; then
    echo "fresh RUN_DIR is not empty: ${run_dir}" >&2
    exit 2
  fi
fi
if [[ "${submit_dry_run}" == "0" ]]; then
  mkdir -p "${run_dir}" "${log_root}"
fi

node_env=(
  "NNODES=${nnodes}"
  "NPROC_PER_NODE=${gpus_per_node}"
  "MICRO_BSZ=${micro_bsz}"
  "GRADIENT_ACCUMULATION=${gradient_accumulation}"
  "PYTHON_BIN=${python_bin}"
  "JOB_NAME=${job_name}"
  "RUN_DIR=${run_dir}"
  "WORLDGROUND3D_FATAL_MARKER=${fatal_marker}"
  "VLMDET3D_DEBUG_NONFINITE_GRADS=${debug_nonfinite_grads}"
  "TRAIN_CONFIG=${train_config}"
  "LAUNCH_DRY_RUN=0"
)
if [[ -n "${checkpoint_every}" ]]; then
  node_env+=("CHECKPOINT_EVERY=${checkpoint_every}")
fi
for name in \
  MODEL_CONFIG RECIPE \
  QWEN_MODEL_ID QWEN_REVISION QWEN_ATTENTION_BACKEND WORLDGROUND3D_FA4_PATH \
  WORLDGROUND3D_WORKSPACE HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_HUB_OFFLINE \
  TRANSFORMERS_OFFLINE PYTHONPATH WORLDGROUND3D_DATA_ROOT WORLDGROUND3D_SOURCES WORLDGROUND3D_SPLITS \
  GROUNDING3D_DATA_ROOT GROUNDING3D_LEGACY_DATA_ROOT \
  GROUNDING_TRAINING_DATA_ROOT GROUNDING_ANNOTATION_OVERLAY_ROOT WORLDGROUND3D_TRAINING_META \
  WORLDGROUND3D_NUM_EPOCHS WORLDGROUND3D_TOTAL_STEPS WORLDGROUND3D_BENCHMARK_TOTAL_STEPS \
  GROUNDVERSE_MAX_SAMPLES GROUNDVERSE_TRAIN_ROWS MIN_PIXELS MAX_PIXELS NUM_WORKERS \
  WORLDGROUND3D_RESIZE_CANVAS WORLDGROUND3D_RESIZE_SCALE_MIN WORLDGROUND3D_RESIZE_SCALE_MAX \
  WORLDGROUND3D_AUGMENTATION_POLICY WORLDGROUND3D_PIXEL_BUDGET WORLDGROUND3D_ASPECT_RATIO_MIN \
  WORLDGROUND3D_ASPECT_RATIO_MAX WORLDGROUND3D_INTRINSICS_KEEP_PROB \
  CACHE_DECODED_RECORD \
  PREFETCH_FACTOR EMPTY_CACHE_DIAG_INTERVAL \
  MICRO_BSZ GRADIENT_ACCUMULATION SEQ_LEN SHUFFLE_BLOCK_SIZE DATA_SEED \
  QWEN_TRAINABLE QWEN_GRADIENT_CHECKPOINTING QWEN_ONLINE_PACKING \
  QWEN_LORA_RANK QWEN_LORA_ALPHA QWEN_LORA_DROPOUT \
  USE_LIGER_KERNEL \
  WORLDGROUND3D_ACTIVATION_CHECKPOINTING WORLDGROUND3D_DECODER_SELF_ATTENTION_FP32 \
  WORLDGROUND3D_DECODER_SELF_ATTENTION_BACKEND \
  WORLDGROUND3D_DECODER_CROSS_ATTENTION_BACKEND ENABLE_SAVE_CKPT \
  LR MIN_LR_RATIO WEIGHT_DECAY WARMUP_STEPS SNAPSHOT_EVERY KEEP_CKPT_NUM WORLDGROUND3D_SIDECAR_EVERY \
  REDUCE_BUCKET_SIZE FAIL_FAST_ON_NAN_GRAD LOAD_CKPT_FOLDER WORLDGROUND3D_SIDECAR; do
  if [[ -n "${!name:-}" ]]; then
    node_env+=("${name}=${!name}")
  fi
done

node_argv=(
  env "${node_env[@]}"
  bash "${train_launch_script}"
)
printf -v node_command '%q ' "${node_argv[@]}"
node_command="${node_command% }"

submit_command=(
  "${submit_job_bin}"
  --gpu "${gpus_per_node}"
  --tasks_per_node 1
  --nodes "${nnodes}"
  --name "${submit_name}"
  --image="${image}"
  --logroot "${log_root}"
  --email_mode never
  --duration "${duration_hours}"
  --account "${account}"
  --retries "${retries}"
  --dependent_clones 0
  --save_jobid "${job_id_file}"
  --command "${node_command}"
  "$@"
)
if [[ "${enable_autoresume}" == "1" ]]; then
  submit_command+=(--autoresume_uninstrumented)
fi
# submit_job embeds its internal name in unquoted shell paths. Keep that name
# space-free, and override only the Slurm display name in the sbatch directive.
if [[ "${submit_name}" != "${job_name}" ]]; then
  submit_command+=(--more_args="--job-name=\"${job_name}\"")
  # The upstream default output path contains %x (the display name). Keep
  # scheduler and step logs in the existing, space-free submission directory.
  submit_command+=(--outfile "${log_root}/slurm-%j.log")
  submit_command+=(--more_srun_args="--output=${log_root}/slurm-step-%J.log")
fi
printf -v quoted_submit '%q ' "${submit_command[@]}"
quoted_submit="${quoted_submit% }"
printf -v quoted_tmux_log '%q' "${tmux_log}"
printf -v quoted_exit_file '%q' "${log_root}/submit_exit_code.txt"

tmux_body="set -o pipefail; ${quoted_submit} 2>&1 | tee -a ${quoted_tmux_log}; status=\${PIPESTATUS[0]}; echo \${status} > ${quoted_exit_file}; echo submit_job_exit=\${status}; exec bash"
printf -v quoted_tmux_body '%q' "${tmux_body}"
tmux_command="bash -lc ${quoted_tmux_body}"

if [[ "${submit_dry_run}" == "1" ]]; then
  echo "tmux_session=${tmux_session}"
  echo "world_size=$((nnodes * gpus_per_node))"
  echo "node_command=${node_command}"
  echo "tmux_command=${tmux_command}"
  exit 0
fi

if tmux has-session -t "=${tmux_session}" 2>/dev/null; then
  echo "tmux session already exists: ${tmux_session}" >&2
  exit 2
fi

tmux new-session -d -s "${tmux_session}" "${tmux_command}"
echo "submitted from tmux session: ${tmux_session}"
echo "attach with: tmux attach -t ${tmux_session}"
echo "submission log: ${tmux_log}"
echo "scheduler job id file: ${job_id_file}"
