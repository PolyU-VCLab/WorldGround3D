# Training

This guide covers the model configuration, data recipes, environment, and the two-stage training schedule of WorldGround3D. For the camera-frame box convention used everywhere in the code, see the [geometry contract](LOCAL_BOX_AXES.md).

- [Model configuration](#model-configuration)
- [Data recipes](#data-recipes)
- [Environment and data](#environment-and-data)
- [Stage 1 and stage 2](#stage-1-and-stage-2)
- [Cluster submission](#cluster-submission)

## Model configuration

The default preset is [`configs/models/worldground3d.json`](../configs/models/worldground3d.json). Select it with `MODEL_CONFIG=worldground3d` or pass a custom JSON path.

| Component | Setting |
|:--|:--|
| **Backbone** | Qwen3.5-2B (`15852e8c16360a2fea060d615a32b45270f8a8fc`), all-linear LoRA with rank 16, alpha 64, dropout 0.05 |
| **Detector** | 6-layer, width-1024 direct DETR with fixed GT cuboid axes and 2D vision-memory position encoding |
| **Camera and depth** | No camera encoding in the detector. Virtual center depth `Z_virtual = Z_metric * 900 / sqrt(fx * fy)` (`virtual_focal=900.0`) |
| **Auxiliary supervision** | Surface16 `virtual_xyz` offsets predicted from object queries and normalized pixel coordinates, decoded back to metric meters with GT intrinsics for a Smooth L1 loss (`beta_m=0.1`, `weight=0.2`). The head is train-only; inference is RGB-only |

Training resizes to a 1024×1024 canvas with aspect-preserving scale jitter `0.75–1.25` and center crop or padding, without horizontal flip. Input intrinsics are kept with probability `0.8` by default (`WORLDGROUND3D_INTRINSICS_KEEP_PROB`), but intrinsics never enter the detector: training always decodes virtual depth and Surface16 targets with GT intrinsics, the intrinsics head is supervised on every valid sample, and inference without K decodes with predicted intrinsics.

## Data recipes

Select a recipe with `RECIPE=main|ablation`, or pass any explicit `WORLDGROUND3D_TRAINING_META=/path/to/recipe.json`.

Each recipe is one JSON file: shared settings in `defaults`, one inline entry per task with its `repeat`, and the expected row and step `budget`. Category negative-sampling pools live in the shared [`recipes/category_pools.json`](../recipes/category_pools.json) and are referenced by `"<source>/<split>"`. The recipe identity stored in sampler checkpoints is the SHA-256 of the expanded recipe content.

| Recipe | Path | Expanded rows | Padded rows | Purpose |
|:--|:--|--:|--:|:--|
| `main` (default) | [`recipes/main.json`](../recipes/main.json) | 45,199,072 | 45,199,360 | Main multi-task mixture ([per-source mixture](#main-recipe)) |
| `ablation` | [`recipes/ablation.json`](../recipes/ablation.json) | 4,475,062 | 4,475,392 | 10% ablation mixture: `fraction: 0.1` keeps a deterministic, seeded subset of every partition |

Validate a recipe from metadata only, or against a local dataset root:

```bash
python tools/check_recipe.py --recipe main --metadata-only
python tools/check_recipe.py --recipe ablation --data-root /path/to/data/data_3d
```

### Main recipe

`recipes/main.json` is one pass over a budgeted mixture of 44 tasks. Epochs are task repeats relative to the valid query or frame inventory of each partition (category repeats include `keep_probability`); share is the fraction of the 45,199,072 expanded rows.

| Source | Share (%) | Category | Visual prompt | Referring & reasoning |
|:--|--:|--:|--:|--:|
| Hypersim | 24.0 | 24 | 24 | 2 |
| ARKitScenes | 14.3 | 24 | 24 | 2 |
| FoundationPose Synthetic | 10.3 | 1 | 1 | 2 |
| nuScenes | 9.0 | 36 | 36 | 2 |
| Objects365 | 6.5 | 0.25 | — | — |
| EmbodiedScan / ARKitScenes | 6.3 | 1 | 2 | 2 |
| WildDet3D `train_essential` | 5.0 | 3 | 3 | — |
| Objectron | 4.4 | 24 | 24 | 2 |
| EmbodiedScan / 3RScan | 4.2 | 1 | 2 | 2 |
| CODa | 3.8 | 6 | 6 | 2 |
| Open Images V6 | 2.7 | 0.25 | — | — |
| CA-1M | 2.6 | — | 2 | 2 |
| EmbodiedScan / Matterport3D | 2.0 | 1 | 2 | 2 |
| SUN RGB-D | 1.7 | 24 | 24 | 2 |
| Waymo | 1.5 | 6 | 6 | 2 |
| KITTI | 1.3 | 36 | 36 | 2 |
| 3EED | 0.5 | 6 | 6 | 2 |

The six Omni3D sources use `train` and `val`; the others use their training splits. The counting sources in the data release (CLOC, KubriCount, Open World Dense) are not part of this recipe. The `ablation` recipe keeps the 10% subset and the mixture used for the ablation study.

## Environment and data

Use Python 3.11+ and a CUDA-compatible PyTorch build:

```bash
python -m pip install -r requirements.txt
python -m pip install 'flash-linear-attention[cuda]'
python -m pip install flash-attn causal-conv1d --no-build-isolation
python tools/check_worldground3d_accelerators.py --imports-only
```

For the existing training container, only its validated overlay is needed:

```bash
python -m pip install --no-deps --target runtime/python liger-kernel==0.8.2
```

The training data is released as [`VCLab-PolyU/WorldGround3D-Data`](https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Data) (2.63 TB). Download it and point the trainer at the checkout:

```bash
hf download VCLab-PolyU/WorldGround3D-Data --repo-type dataset --local-dir /path/to/data/data_3d
python /path/to/data/data_3d/verify_download.py          # add --sha256 to check content hashes
export GROUNDING_TRAINING_DATA_ROOT=/path/to/data/data_3d
export HF_HOME=/path/to/huggingface/cache
```

To try the pipeline first, download a single partition with `--include 'data/kitti/val/**'`; the [data card](https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Data) describes the layout and the standalone reader.

Both recipes require the public package release `worldground3d_waymo_camera_v2_20261026` (`PACKAGE.json` SHA-256 `b7730c765c3a5d0166cf9a9a017215528518a2faeb26753b08e9933d19336455`).

**Waymo camera eligibility.** Waymo v2 keeps previously eligible FRONT-image targets with positive top-LiDAR point counts and a nonempty `most_visible_camera_name`. Geometry is unchanged from the unfiltered package: original FRONT-synchronized boxes where selected, original native LiDAR fallback otherwise.

## Stage 1 and stage 2

### Stage 1

`scripts/stage1.sh` accepts positional `[RECIPE] [RUN_DIR] [MODEL_CONFIG]` or environment variables:

```bash
# Single-node 8-GPU ablation run (10% recipe)
MIN_LR_RATIO=0.01 bash scripts/stage1.sh ablation runs/ablation

# Multi-node main-recipe training at global batch 1024 (run on each node with NODE_RANK=0..NNODES-1)
export NNODES=8 NPROC_PER_NODE=8 MICRO_BSZ=16 GRADIENT_ACCUMULATION=1
export MASTER_ADDR=<address-of-node-0> MASTER_PORT=29500 RDZV_ID=worldground3d-main
export NODE_RANK=0
bash scripts/stage1.sh main runs/main
```

The released model trained stage 1 for one recipe epoch at global batch 1,024 (checkpoint step 44,208) with learning rate 2e-4 and 500 warm-up steps.

### Stage 2

Stage 2 fine-tunes a stage-1 sidecar. `configs/stage2.py` inherits the model preset directly from `<SIDECAR>/worldground3d_config.json`, defaults to the released stage-2 setting (`LR=2e-6`, `MIN_LR_RATIO=0.1`, `WARMUP_STEPS=100`), and accepts either a recipe or a frozen-record file (the dataset detects the format):

```bash
bash scripts/stage2.sh /path/to/stage2.meta.json runs/stage2 /path/to/sidecar
```

The released stage-2 schedule ships with the data under `posttrain/` and is summarized in [`recipes/stage2.jsonl`](../recipes/stage2.jsonl): **512,000 samples** over 15 3D sources (2D-only sources are excluded), run for 2,000 steps at global batch 256 (2 nodes × 8 GPUs × micro-batch 16). Materialize it with `python /path/to/data/data_3d/posttrain/prepare.py --output-dir <dir>`; `posttrain/setting.env` holds the exact launch environment.

- **Stage-1 replay (`posttrain/replay.jsonl.gz`, 256,000 samples / 50%)**: rebalanced replay across all 15 3D sources (136,979 category, 99,700 visual prompt, 19,321 referring & reasoning).
- **Focused pairs (`posttrain/target_pairs.csv`, 256,000 samples / 50%)**: paired clean category and visual-prompt samples (128,000 each) drawn from the 6 Omni3D `train` splits (Hypersim, ARKitScenes, Objectron, nuScenes, SUN RGB-D, KITTI).

| Source | Total | Share (%) | Replay (Cat / Vis / Ref) | Focused Pairs (Cat / Vis) |
|:--|--:|--:|--:|--:|
| Hypersim | 173,060 | 33.8 | 43,376 / 34,762 / 1,070 | 46,926 / 46,926 |
| ARKitScenes | 78,835 | 15.4 | 21,887 / 15,600 / 570 | 20,389 / 20,389 |
| Objectron | 77,526 | 15.1 | 15,195 / 12,308 / 959 | 24,532 / 24,532 |
| nuScenes | 73,913 | 14.4 | 15,086 / 15,216 / 759 | 21,426 / 21,426 |
| SUN RGB-D | 41,325 | 8.1 | 13,623 / 6,582 / 800 | 10,160 / 10,160 |
| KITTI | 19,111 | 3.7 | 4,940 / 4,247 / 790 | 4,567 / 4,567 |
| WildDet3D `train_essential` | 12,301 | 2.4 | 7,833 / 4,468 / 0 | — |
| EmbodiedScan / 3RScan | 7,309 | 1.4 | 5,435 / 927 / 947 | — |
| EmbodiedScan / ARKitScenes | 6,830 | 1.3 | 3,280 / 2,178 / 1,372 | — |
| FoundationPose Synthetic | 6,246 | 1.2 | 3,096 / 364 / 2,786 | — |
| CA-1M | 4,718 | 0.9 | 0 / 1,688 / 3,030 | — |
| CODa | 4,434 | 0.9 | 2,713 / 472 / 1,249 | — |
| EmbodiedScan / Matterport3D | 3,723 | 0.7 | 2,368 / 424 / 931 | — |
| Waymo | 1,592 | 0.3 | 956 / 378 / 258 | — |
| 3EED | 1,077 | 0.2 | 134 / 109 / 834 | — |
| **Total** | **512,000** | **100.0** | **136,979 / 99,700 / 19,321** | **128,000 / 128,000** |

## Cluster submission

With `submit_job` on a Slurm cluster:

```bash
export SUBMIT_JOB=/path/to/cluster/submit_job
export IMAGE=<container-image>
export ACCOUNT=<cluster-account>
export PARTITION=batch
export RECIPE=main MODEL_CONFIG=worldground3d
export NNODES=8 NPROC_PER_NODE=8 MICRO_BSZ=16 GRADIENT_ACCUMULATION=1
export RUN_DIR=/path/to/new/training-run
bash scripts/submit_stage.sh            # STAGE=1 by default
```

For stage 2 on the cluster, pass `STAGE=2`, `WORLDGROUND3D_SIDECAR=/path/to/sidecar`, and `WORLDGROUND3D_TRAINING_META=/path/to/stage2.meta.json`. Fresh submissions require an empty `RUN_DIR`; to resume an interrupted run, set `REQUIRE_FRESH_RUN=0`.

After training, export a distributed checkpoint for inference with `python tools/evaluate_worldground3d.py --export-only`. The export includes the Qwen files in `backbone/`, the trainable weights, the configuration, and the public v1 manifest; the loader requires a `worldground3d-sidecar-v1` manifest.
