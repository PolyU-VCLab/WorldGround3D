#!/usr/bin/env bash
# Submit scripts/evaluate.sh as one 8-GPU cluster job; arguments are passed through.
#   bash scripts/submit_eval.sh BENCHMARK [PROMPT]  |  bash scripts/submit_eval.sh suite
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ $# -ge 1 ]] || { echo "usage: $0 BENCHMARK [PROMPT] | suite" >&2; exit 2; }
: "${SUBMIT_JOB:?Cluster submit_job executable required}"
: "${IMAGE:?Container image required}"
: "${ACCOUNT:?Cluster account required}"
: "${CHECKPOINT:?Checkpoint directory required}"
EVAL_ROOT="${EVAL_ROOT:-$repo/runs/eval/$(basename "$CHECKPOINT")}"
log_root="${OUT_ROOT:-$EVAL_ROOT}/submit_job/$(IFS=-; echo "$*")"
mkdir -p "$log_root"
command=(env "CHECKPOINT=$CHECKPOINT" "EVAL_ROOT=$EVAL_ROOT" "INTRINSICS=${INTRINSICS:-provided}"
    "DATA_ROOT=${DATA_ROOT:-$repo/data/WorldGround3D-Bench}"
    ${OUT_ROOT:+"OUT_ROOT=$OUT_ROOT"} "WILDDET3D_ROOT=${WILDDET3D_ROOT:-}"
    "HF_HOME=${HF_HOME:-$repo/.cache/huggingface}" "PYTHONPATH=${PYTHONPATH:-}"
    "PYTHON_BIN=${PYTHON_BIN:-python}" "METRIC_PYTHON=${METRIC_PYTHON:-${PYTHON_BIN:-python}}"
    "NPROC_PER_NODE=${NPROC_PER_NODE:-8}" "BATCH_SIZE=${BATCH_SIZE:-4}"
    "VISUAL_QUERY_MODE=${VISUAL_QUERY_MODE:-independent}"
    bash "$repo/scripts/evaluate.sh" "$@")
printf -v quoted '%q ' "${command[@]}"
exec "$SUBMIT_JOB" --gpu 8 --nodes 1 --tasks_per_node 1 --name eval --image="$IMAGE" \
    --account "$ACCOUNT" --partition "${EVAL_PARTITION:-batch_singlenode}" --qos "${QOS:-normal}" \
    --duration "${EVAL_DURATION_HOURS:-4}" --retries 0 --dependent_clones 0 --autoresume_uninstrumented --email_mode never \
    --workdir "$repo" --mounts "${MOUNTS:-/lustre:/lustre}" --notimestamp \
    --logroot "$log_root" --save_jobid "$log_root/job_id.txt" --command "$quoted"
