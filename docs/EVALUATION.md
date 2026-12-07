# Evaluation

All evaluation data comes from [`VCLab-PolyU/WorldGround3D-Bench`](https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Bench). Everything is organized by its five HF configs (benchmarks) and their splits (prompt types):

| Benchmark | Prompts | Standard suite | Report |
|---|---|---|---|
| `worldground3d_bench` | `text` | `text` | Center-distance AP, ATE, ASE, canonical AOE/ODS (overall, ID, OOD, 4 positive categories) + ZT@0.35 |
| `omni3d` | `text`, `bbox`, `point` | `text`, `bbox` | Oriented 3D IoU AP, overall + 6 subsets |
| `wilddet3d_bench` | `text`, `bbox`, `point` | `text`, `bbox` | Center-distance AP, AP_r, AP_c, AP_f |
| `av2` | `text`, `bbox`, `point` | `text` | Center-distance AP, mATE, mASE, canonical mAOE/ODS |
| `scannet` | `text`, `bbox`, `point` | `text` | Center-distance AP, mATE, mASE, canonical mAOE/ODS |

`text` is the free-form instruction on `worldground3d_bench` and the category name on the detection benchmarks. `python -m evalkit list` prints this table.

## Scorer setup

Evaluation dependencies are part of `requirements.txt`. The official scorer additionally needs a pinned WildDet3D checkout and its CPU overlap backend:

```bash
git clone https://github.com/allenai/WildDet3D.git /path/to/WildDet3D
git -C /path/to/WildDet3D checkout 1b8aa52b6ff3f00d0ebfa07175efc0c0c440964a
CUDA_VISIBLE_DEVICES='' python -m pip install --no-deps --no-build-isolation \
  git+https://github.com/SysCV/vis4d_cuda_ops.git@d2478d80045b62f85be19235981a63ea9bc8db66
export WILDDET3D_ROOT=/path/to/WildDet3D
```

## Run

```bash
export CHECKPOINT=/path/to/sidecar          # or a trusted training checkpoint (exported automatically)
export INTRINSICS=provided                  # or predicted (no GT K enters the model)
export WILDDET3D_ROOT=/path/to/WildDet3D    # pinned official scorer, see Scorer setup

bash scripts/evaluate.sh omni3d bbox        # one task: BENCHMARK [PROMPT], PROMPT defaults to text
bash scripts/evaluate.sh suite              # the standard seven tasks
bash scripts/submit_eval.sh suite           # same, as one 8-GPU cluster job
```

Monitor a cluster job with timeout-safe polling:

```bash
python scripts/monitor.py --job-id-file runs/eval/<checkpoint name>/submit_job/suite/job_id.txt --output status.json
```

Results go to `$EVAL_ROOT/<benchmark>/<prompt>-<intrinsics>/metrics/` (default `EVAL_ROOT=runs/eval/<checkpoint name>`; `OUT_ROOT` overrides a single task). Other knobs: `NPROC_PER_NODE` (8), `BATCH_SIZE` (4), `PYTHON_BIN`, `METRIC_PYTHON` (separate scoring environment), `VISUAL_QUERY_MODE` (`independent`).

## Data

`DATA_ROOT` (default `data/WorldGround3D-Bench`) is a plain local checkout of the HF repo; nothing else is needed, GT and query labels are read from its Parquet files. A benchmark missing from it is downloaded on first use, together with only the RGB shards its frames reference (depth is not needed for RGB-only evaluation). To prepare data ahead of time:

```bash
huggingface-cli login                                   # or export HF_TOKEN
python -m evalkit download                              # all benchmarks; or e.g. `download omni3d av2`
python -m evalkit verify omni3d                         # file sizes against MANIFEST.json
python -m evalkit sources                               # frames/objects per official source
```

The download records the resolved commit in `DATA_ROOT/REVISION`. Reading the Parquet files requires `pyarrow>=20`.

GT boxes use the training contract `local_xyz_lwh_v1` (local X=L, Y=W, Z=H; see [LOCAL_BOX_AXES.md](LOCAL_BOX_AXES.md)). The pinned WildDet3D scorer keeps its historical WHL dimensions with a local-LHW rotation; `evalkit/geometry.py` is the only conversion between the two, for both official annotations and predictions. It mirrors `geometry.py` in the HF repository.

## Caching and reproducibility

Each output directory records the checkpoint files and `MANIFEST.json` (size and mtime), benchmark, prompt, intrinsics mode and preprocessing in `workflow.json` before honoring any cached stage. A changed identity requires a new directory. Stages finish with `INFERENCE_DONE`, `METRICS_DONE`, then `DONE`; rerunning a completed task is a no-op.

## Implementation map

| Stage | Implementation |
|---|---|
| Benchmark registry, HF download, local media | `evalkit/benchmarks.py` |
| Box contract and scorer boundary | `evalkit/geometry.py` |
| Detection sources (frames + official annotations) | `evalkit/catalog.py`, `evalkit/parquet.py` |
| Detection inference (`text`, `bbox`, `point`) | `evalkit/worldground3d_omni3d.py`, visual prompts in `evalkit/visual.py` |
| Omni3D assets / scoring | `evalkit/omni3d.py` / `tools/evaluate_omni3d_wilddet3d_fast.py` (`evalkit/wilddet3d.py`) |
| WildDet3D-Bench, AV2, ScanNet assets and scoring | `evalkit/native.py` |
| WorldGround3D inference / scoring | `tools/evaluate_worldground3d.py` / `evalkit/worldground3d.py` |
| Canonical orientation summary | `evalkit/canonical.py` |

Detection benchmarks derive their queries from the official annotations under `benchmarks/<benchmark>/official_annotations/` with the pinned WildDet3D filters; for example, the rebuilt Omni3D KITTI query set matches the 5,723 rows of `omni3d/text` exactly. Module commands such as `python -m evalkit.native score ...` remain available for rescoring saved predictions without new inference.

## WorldGround3D-Bench

The benchmark has 17,371 instructions, including 3,788 zero-target queries and 19,047 GT objects (`benchmarks/worldground3d_bench/text`). RGB, the instruction and the selected intrinsics setting are the only model inputs; no GT box or target count is provided.

```bash
# Inference: one atomic JSON file per query under inference/queries
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  tools/evaluate_worldground3d.py \
  --checkpoint /path/to/sidecar --data-root data/WorldGround3D-Bench \
  --out /path/to/new-run/inference --intrinsics-mode provided

# Scoring saved predictions (no GPU)
python -m evalkit.worldground3d --data-root data/WorldGround3D-Bench \
  --predictions /path/to/new-run/inference/queries \
  --out /path/to/new-run/metrics --workers 4
```

Use `--intrinsics-mode predicted` for a separate no-K run, and a new empty output directory for scoring. `--validate-only` checks every query and prediction without computing metrics. Each prediction file holds the exact `record_id`, `query` and an explicit `predictions` list (empty for a valid abstention). The default `--prediction-convention legacy_whl_lhw` matches the model output (`score`, `center_cam`, WHL `dimensions`, `rotation_sincos` or local-LHW `R_cam`); `local_xyz_lwh_v1` accepts `center_cam_xyz`, `dimensions_lwh_m` and `rotation_cam_3x3`. Invalid numeric geometry counts as an invalid prediction and is never repaired using GT. No confidence cutoff, NMS or GT scaling is applied; the pinned evaluator retains its max-100 rule.

Report **AP, ATE, ASE, AOE, AOE_Sym, AOE_Canonical, ODS, ODS_Sym, ODS_Canonical**. AP uses center distance relative to GT half-diagonal with multipliers 0.50–1.00 in steps of 0.05. ODS uses `(3*AP + 1-ATE + 1-ASE + 1-AOE_variant)/6`. AP/ODS are fractions in JSON and percentages in tables; errors are dimensionless.

`metrics.json` has seven detection-score groups: overall, in-domain and out-of-domain (all queries), plus four mutually exclusive positive-only categories (appearance 993, spatial 5,026, intent 4,617, composition 2,947). Groups come from the Parquet columns `domain` (ScanNet and AV2 are out-of-domain) and `partition_category`. Zero-target queries have no AP/ODS and stay in the overall/domain scores. Do not average category AP to reconstruct overall AP.

**Zero-target accuracy (ZT@0.35)** is written to `zero_target_summary.json` (overall and per domain): a zero-target query scores 1 iff its output is valid and no prediction has score ≥ 0.35. `valid_response=false`, `parse_error=true` or any invalid prediction scores 0 and stays in the denominator. Report it beside AP; it does not filter or rescore AP/ODS inputs.

`partition_category` is one of appearance/spatial/intent/composition/zero_target; `semantic_category`/`semantic_subcategory` keep text-only semantics even for zero-target queries. These are evaluation metadata, never inference inputs. See the dataset's `EVALUATION.md` for the full schema and taxonomy definitions.

## Canonical orientation reporting

Use explicitly named `AOE_Canonical` and `ODS_Canonical` as the primary orientation/ODS fields. Always retain raw `AOE`, `AOE_Sym`, `ODS`, and `ODS_Sym` for audit. Do not relabel raw AOE as canonical AOE. WildDet3D-Bench results come from `metrics_distance`, not the optional IoU `metrics` block.

The pinned evaluator normalizes the prediction and GT rotation separately: swap W/L with a local Y rotation when W>L, then fold yaw to [0, pi). This removes the four-way local-Y representation ambiguity; it is not a full 24-symmetry metric or GT-based best-axis search. Canonicalization changes neither center-distance AP nor the stored GT. The existing ASE definition is retained.

Every run writes `metrics/canonical_summary.json` beside the raw metrics. For an older completed run:

```bash
python -m evalkit.canonical --metrics /path/to/metrics.json --out /path/to/canonical_summary.json
```

For Omni3D pass `wilddet3d_metrics.json`; for WorldGround3D pass its aggregate `metrics.json`. `evalkit.canonical.canonicalize_box_whl` provides a fixed, GT-independent paired dimension/rotation transform for the legacy WHL/local-LHW contract; applying it to an LWH rotation without adapting axes is invalid.

## Point prompts

`bash scripts/evaluate.sh wilddet3d_bench point` (likewise for `omni3d`, `av2`, `scannet`). Each eligible GT 2D box supplies its center after clipping to image bounds. Only this positive point and the generic `object` prompt enter the model; category names are used only for offline grouping, and GT 3D boxes and depth never enter inference. The eligible-object list and metric filtering match the `bbox` protocol. A box center can be ambiguous for occluded objects; this is a deterministic box-center protocol, not mask-interior clicking. Point mode is identified as `point_monocular` in the metric metadata.
