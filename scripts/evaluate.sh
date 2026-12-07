#!/usr/bin/env bash
# Evaluate one WorldGround3D-Bench task, or the standard seven-task suite.
#
#   bash scripts/evaluate.sh BENCHMARK [PROMPT]
#   bash scripts/evaluate.sh suite
#
# BENCHMARK  worldground3d_bench | omni3d | wilddet3d_bench | av2 | scannet
# PROMPT     text (default) | bbox | point   -- the HF split names
#
# Environment
#   CHECKPOINT       sidecar or trusted training checkpoint (required)
#   INTRINSICS       provided (default) | predicted
#   DATA_ROOT        local WorldGround3D-Bench checkout (default data/WorldGround3D-Bench);
#                    missing benchmarks are downloaded from HF on first use
#   EVAL_ROOT        results base (default runs/eval/<checkpoint name>)
#   OUT_ROOT         single-task output directory (default $EVAL_ROOT/<benchmark>/<prompt>-<intrinsics>)
#   NPROC_PER_NODE (8), BATCH_SIZE (4), PYTHON_BIN, METRIC_PYTHON, VISUAL_QUERY_MODE (independent)
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$repo"
usage() { sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }
[[ $# -ge 1 && $# -le 2 ]] || usage
: "${CHECKPOINT:?CHECKPOINT (sidecar or trusted training checkpoint) is required}"
export DATA_ROOT="${DATA_ROOT:-$repo/data/WorldGround3D-Bench}"
export EVAL_ROOT="${EVAL_ROOT:-$repo/runs/eval/$(basename "$CHECKPOINT")}"
k_mode="${INTRINSICS:-provided}"
case "$k_mode" in provided|predicted) ;; *) echo "Unsupported INTRINSICS=$k_mode" >&2; exit 2 ;; esac

if [[ "$1" == suite ]]; then
    [[ $# -eq 1 && -z "${OUT_ROOT:-}" ]] || { echo "suite takes no PROMPT/OUT_ROOT; set EVAL_ROOT instead" >&2; exit 2; }
    for task in worldground3d_bench/text omni3d/text omni3d/bbox wilddet3d_bench/text wilddet3d_bench/bbox av2/text scannet/text; do
        bash "${BASH_SOURCE[0]}" "${task%/*}" "${task#*/}"
    done
    exit 0
fi

benchmark="$1"
prompt="${2:-text}"
case "$benchmark/$prompt" in
    worldground3d_bench/text) prompt_mode=instruction ;;
    omni3d/text|wilddet3d_bench/text|av2/text|scannet/text) prompt_mode=category ;;
    omni3d/bbox|wilddet3d_bench/bbox|av2/bbox|scannet/bbox) prompt_mode=box ;;
    omni3d/point|wilddet3d_bench/point|av2/point|scannet/point) prompt_mode=point ;;
    *) echo "Unsupported task $benchmark/$prompt" >&2; usage ;;
esac
case "$benchmark" in
    av2) source_config=wilddet3d_argoverse2_ood ;;
    scannet) source_config=wilddet3d_scannet_ood ;;
    *) source_config="$benchmark" ;;
esac
OUT_ROOT="${OUT_ROOT:-$EVAL_ROOT/$benchmark/$prompt-$k_mode}"

export PYTHONPATH="$repo/runtime/python:$repo${PYTHONPATH:+:$PYTHONPATH}"
export WORLDGROUND3D_FLA_SAFE_CHUNK_O=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1
python_bin="${PYTHON_BIN:-python}"
metric_python="${METRIC_PYTHON:-$python_bin}"
nproc="${NPROC_PER_NODE:-8}"
assets="${ASSETS_ROOT:-$OUT_ROOT/assets}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/worldground3d-eval-${SLURM_JOB_ID:-$$}/triton}"
mkdir -p "$OUT_ROOT" "$assets" "$DATA_ROOT"
exec 9>"$OUT_ROOT/.workflow.lock"
flock -n 9 || { echo "Evaluation already active: $OUT_ROOT" >&2; exit 2; }
(
    flock 6
    if [[ ! -f "$DATA_ROOT/MANIFEST.json" || ! -f "$DATA_ROOT/benchmarks/$benchmark/frames.parquet" ]]; then
        "$python_bin" -m evalkit download "$benchmark" --data-root "$DATA_ROOT"
    fi
) 6>"$DATA_ROOT/.download.lock"
(
    flock 7
    if [[ ! -f "$CHECKPOINT/worldground3d_manifest.json" || ( ! -f "$CHECKPOINT/worldground3d.safetensors" && ! -f "$CHECKPOINT/worldground3d.bin" ) ]]; then
        "$python_bin" tools/evaluate_worldground3d.py --data-root "$DATA_ROOT" --checkpoint "$CHECKPOINT" --out "$OUT_ROOT" --export-only
    fi
) 7>"$CHECKPOINT/.export.lock"

# Validate cache identity before honoring any completion marker.
"$python_bin" - "$OUT_ROOT" "$CHECKPOINT" "$DATA_ROOT" "$benchmark" "$prompt" "$k_mode" <<'CHECK'
import json, os, sys
from pathlib import Path
from evalkit.benchmarks import fingerprint
out, checkpoint, dataset = map(Path, sys.argv[1:4])
identity = {'checkpoint': str(checkpoint.resolve()),
    'checkpoint_files': {p.name: fingerprint(p) for p in sorted(checkpoint.glob('worldground3d*')) if p.is_file()},
    'dataset': str(dataset.resolve()), 'dataset_manifest': fingerprint(dataset/'MANIFEST.json'),
    'benchmark': sys.argv[4], 'prompt': sys.argv[5], 'intrinsics': sys.argv[6],
    'preprocessing': {k: os.environ.get(k, default) for k, default in {
        'WORLDGROUND3D_AUGMENTATION_POLICY':'full_frame', 'WORLDGROUND3D_PIXEL_BUDGET':'1048576',
        'WORLDGROUND3D_RESIZE_CANVAS':'1024', 'WORLDGROUND3D_EVAL_RESIZE_SCALE':'1.0',
        'WORLDGROUND3D_ASPECT_RATIO_MIN':'0.5', 'WORLDGROUND3D_ASPECT_RATIO_MAX':'2.0'}.items()}}
if os.environ.get('VISUAL_QUERY_MODE', 'independent') != 'independent':
    identity['visual_query_mode'] = os.environ['VISUAL_QUERY_MODE']
    identity['visual_prompts_per_query_max'] = 100
state = out/'workflow.json'
if state.exists():
    if json.loads(state.read_text()) != identity:
        raise SystemExit('Incompatible checkpoint/data/prompt/K/preprocessing cache: use a new output directory')
elif any((out/p).exists() for p in ['inference','metrics','INFERENCE_DONE','METRICS_DONE','DONE']):
    raise SystemExit('Unversioned evaluation cache: use a new output directory')
else:
    tmp = state.with_suffix('.tmp'); tmp.write_text(json.dumps(identity, indent=2)+'\n'); tmp.replace(state)
CHECK
[[ ! -f "$OUT_ROOT/DONE" ]] || { echo "Already completed $benchmark/$prompt ($k_mode): $OUT_ROOT/metrics"; exit 0; }

if [[ "$benchmark" != worldground3d_bench ]]; then
    exec 8>"$assets/.assets.lock"; flock 8
    native_args=()
    if [[ "$benchmark" == omni3d ]]; then
        if [[ ! -s "$assets/summary.json" ]]; then
            "$python_bin" -m evalkit build-omni3d-assets --data-root "$DATA_ROOT" --out-root "$assets" --overwrite
        fi
    else
        if [[ ! -s "$assets/protocol.json" ]]; then
            "$python_bin" -m evalkit.native build --config "$source_config" --data-root "$DATA_ROOT" --assets "$assets"
        fi
        native_args=(--native-protocol "$assets/protocol.json")
    fi
    flock -u 8
fi

if [[ ! -f "$OUT_ROOT/INFERENCE_DONE" ]]; then
    distributed=(-m torch.distributed.run --nnodes=1 --node-rank=0 --rdzv-backend=static
        --master-addr=127.0.0.1 --master-port="${MASTER_PORT:-29500}" --nproc-per-node="$nproc")
    if [[ "$benchmark" == worldground3d_bench ]]; then
        "$python_bin" "${distributed[@]}" tools/evaluate_worldground3d.py --data-root "$DATA_ROOT" \
            --checkpoint "$CHECKPOINT" --out "$OUT_ROOT/inference" --intrinsics-mode "$k_mode"
    else
        "$python_bin" "${distributed[@]}" -m evalkit.worldground3d_omni3d --sidecar "$CHECKPOINT" \
            --data-root "$DATA_ROOT" --out-dir "$OUT_ROOT/inference" "${native_args[@]}" \
            --batch-size "${BATCH_SIZE:-4}" --top-k 100 --dtype bfloat16 --prompt-mode "$prompt_mode" --intrinsics-mode "$k_mode" \
            --visual-query-mode "${VISUAL_QUERY_MODE:-independent}" \
            --distributed-timeout-seconds "${DISTRIBUTED_TIMEOUT_SECONDS:-1800}" \
            --augmentation-policy "${WORLDGROUND3D_AUGMENTATION_POLICY:-full_frame}" --pixel-budget "${WORLDGROUND3D_PIXEL_BUDGET:-1048576}" \
            --resize-canvas "${WORLDGROUND3D_RESIZE_CANVAS:-1024}" --resize-scale "${WORLDGROUND3D_EVAL_RESIZE_SCALE:-1.0}" \
            --aspect-ratio-min "${WORLDGROUND3D_ASPECT_RATIO_MIN:-0.5}" --aspect-ratio-max "${WORLDGROUND3D_ASPECT_RATIO_MAX:-2.0}"
        [[ -s "$OUT_ROOT/inference/predictions.jsonl" ]]
    fi
    touch "$OUT_ROOT/INFERENCE_DONE"
fi
if [[ ! -f "$OUT_ROOT/METRICS_DONE" ]]; then
    case "$benchmark" in
        omni3d)
            "$metric_python" tools/evaluate_omni3d_wilddet3d_fast.py --predictions "$OUT_ROOT/inference/predictions.jsonl" \
                --json-root "$assets/omni3d_json" --out-dir "$OUT_ROOT/metrics" --eval-scope full --top-k 100 \
                --parallel-workers "$nproc" --parallel-devices cpu
            [[ -s "$OUT_ROOT/metrics/wilddet3d_metrics.json" ]] ;;
        worldground3d_bench)
            "$metric_python" -m evalkit.worldground3d --data-root "$DATA_ROOT" \
                --predictions "$OUT_ROOT/inference/queries" --out "$OUT_ROOT/metrics" --workers "$nproc"
            [[ -s "$OUT_ROOT/metrics/metrics.json" ]] ;;
        *)
            "$metric_python" -m evalkit.native score --config "$source_config" --assets "$assets" \
                --predictions "$OUT_ROOT/inference/predictions.jsonl" --out-dir "$OUT_ROOT/metrics" --prompt-mode "$prompt_mode"
            [[ -s "$OUT_ROOT/metrics/metrics.json" ]] ;;
    esac
    touch "$OUT_ROOT/METRICS_DONE"
fi
if [[ ! -f "$OUT_ROOT/metrics/canonical_summary.json" ]]; then
    canonical_source="$OUT_ROOT/metrics/metrics.json"
    [[ "$benchmark" != omni3d ]] || canonical_source="$OUT_ROOT/metrics/wilddet3d_metrics.json"
    "$metric_python" -m evalkit.canonical --metrics "$canonical_source" --out "$OUT_ROOT/metrics/canonical_summary.json"
fi
touch "$OUT_ROOT/DONE"
echo "Completed $benchmark/$prompt ($k_mode): $OUT_ROOT/metrics"
