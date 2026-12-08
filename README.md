<h1 align="center">🌍 WorldGround3D: Any-Prompt Monocular 3D Grounding in the Wild</h1>

<p align="center"><b>Towards general 3D grounding: any prompt, any camera, any scene, in metric 3D.</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.11709"><img src="https://img.shields.io/badge/arXiv-2612.11709-b31b1b.svg" alt="arXiv"></a>
  <a href="https://paperswithcode.co/api/v1/papers/2612.11709/leaderboard-badge-link?eval=52470"><img src="https://paperswithcode.co/api/v1/papers/2612.11709/leaderboard-badge.svg?eval=52470&live=1" alt="Papers with Code: SOTA on Omni3D"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-Apache_2.0-green.svg" alt="Code License"></a>
  <a href="https://huggingface.co/VCLab-PolyU/WorldGround3D-2B"><img src="https://img.shields.io/badge/Model%20License-Apache_2.0-green.svg" alt="Model License"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue.svg" alt="Python 3.11+">
</p>

<p align="center">
  [<a href="https://arxiv.org/abs/2612.11709"><b>📄 Paper</b></a>]
  [<a href="https://polyu-vclab.github.io/WorldGround3D-page/"><b>🌐 Project Page</b></a>]
  [<a href="https://huggingface.co/VCLab-PolyU/WorldGround3D-2B"><b>🤗 Model</b></a>]
  [<a href="https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Data"><b>🤗 Training Data</b></a>]
  [<a href="https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Bench"><b>🤗 Benchmark</b></a>]
  [<a href="https://huggingface.co/spaces/VCLab-PolyU/WorldGround3D"><b>🎮 Demo</b></a>]
</p>

<p align="center">
  <a href="docs/INFERENCE.md">Inference</a> ·
  <a href="docs/TRAINING.md">Training</a> ·
  <a href="docs/EVALUATION.md">Evaluation</a> ·
  <a href="docs/LOCAL_BOX_AXES.md">Geometry Contract</a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" alt="WorldGround3D: any prompt in, metric 3D boxes out, across phones, RGB-D scanners, car rigs and web images" width="100%">
</p>

**WorldGround3D** is a step toward **general 3D grounding**: a single model that locates whatever a prompt refers to, in metric 3D, from one RGB image taken by any camera in any scene.

Today this capability is split across separate tasks. Monocular 3D detection answers category names. Promptable detectors lift 2D points and boxes into 3D. 3D visual grounding resolves referring expressions, mostly on reconstructed scans or a single driving dataset. Each line of work is tied to its own prompt type, domain, or sensor, while real requests mix all of them: they name a category, point at an object, describe its appearance and spatial relations, imply it through function and intent, or compose several constraints, and they may refer to one object, many, or none. WorldGround3D treats these as one problem. Given an image and **any prompt**, it returns the **complete set of intended objects** with metric 3D boxes, on calibrated and uncalibrated cameras, indoors and outdoors.

We contribute three pieces:

- 🧭 **A unified task.** Categories, points, 2D boxes, and referring and reasoning queries share one model and one output: a target set of any size, including the empty set, in metric 3D.
- 🏭 **Data at scale.** The WorldGround3D Engine turns 3D detection annotations from 12 sources into verified language queries, yielding **WorldGround3D-1M** (1,059,907 training queries) and **WorldGround3D-Bench** (17,371 human-reviewed queries, including unseen domains).
- 🧠 **A general model.** A LoRA-adapted Qwen3.5-2B reasons in language space, and a parallel 3D decoder lifts every target into metric 3D in geometry space.

🏆 WorldGround3D reaches **56.31 ODS** on WorldGround3D-Bench, **+14.3** over the strongest baseline, and the same model also surpasses the promptable 3D detector WildDet3D on Omni3D, on WildDet3D-Bench, and in zero-shot transfer to Argoverse 2 and ScanNet.

## 🎬 Film

<p align="center">
  <a href="https://polyu-vclab.github.io/WorldGround3D-page/#film"><img src="assets/film_cover.jpg" alt="Watch the WorldGround3D film" width="88%"></a>
</p>

<p align="center"><sub>Real clips from phones, tablets, robots, and cars, each grounded in metric 3D by WorldGround3D. Click to watch on the project page (English and 中文).</sub></p>

## 🧠 Method

<p align="center">
  <img src="assets/method.jpg" alt="WorldGround3D-Model overview" width="100%">
</p>

The VLM interprets the image and the prompt. A Fuse module aggregates multi-layer hidden states, and a DETR decoder with 600 parallel queries decodes the **complete target set in one pass**. Candidates with targetness *s* ≥ 0.35 are kept, so a single prompt can select zero, one, or many objects.

| | |
|:--|:--|
| 📍 **2D-prior anchoring** | Every query is bound to an image-plane anchor: learned for language prompts, placed at the point or box center for visual prompts. Heterogeneous prompts share one 2D reference, and 3D lifting reduces to depth, size, and orientation along the camera ray. |
| 📷 **Canonical virtual depth** | Depth is regressed under a canonical focal length *f*<sub>ref</sub> = 900 and rescaled by the true focal length, which resolves the scale–depth ambiguity across cameras. A camera head predicts K̂ when intrinsics are missing, so the same model runs on calibrated and uncalibrated images. |
| 🧱 **Geometry-consistent lifting** | Box centers often lie in empty space. Each query is supervised with up to 16 visible surface points inside its ground-truth box, through a lightweight head that is used only in training and discarded at inference. |

## 📚 Data and Benchmark

<p align="center">
  <img src="assets/data-engine.jpg" alt="WorldGround3D Engine: scheduled query generation, set-of-mark verification, and human review" width="100%">
</p>

The **WorldGround3D Engine** aggregates 12 public 3D sources (5 indoor, 5 outdoor, 2 synthetic) and runs in two VLM stages. **Generation:** a scheduler controls query type and target count, so queries stay diverse. **Verification:** candidate cuboids are projected with instance IDs, and an independent VLM call must pick exactly the scheduled targets; verified IDs bind each query to ground-truth 3D boxes. Benchmark queries come from held-out scenes and two unseen datasets, and five trained reviewers check every query against the image and projected boxes (72% accepted, 19% rewritten, 9% dropped).

| | 🤗 [WorldGround3D-Data](https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Data) (training) | 🤗 [WorldGround3D-Bench](https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Bench) (evaluation) |
|:--|:--|:--|
| Language queries | **WorldGround3D-1M**: 1,059,907 referring and reasoning queries, 4.6% zero-target | 17,371 human-reviewed queries: 59.1% single-target, 19.1% multi-target, 21.8% zero-target |
| Direct prompts | 25.7M category queries and 62.1M box and point prompts | Omni3D, WildDet3D-Bench, Argoverse 2, and ScanNet with category, box, and point prompts, in the same schema |
| Scale | 5.76M frames, 100.8M annotated instances, metric depth for 2.09M frames | 9,262 held-out frames, 19,047 metric 3D cuboids, target depth from <1 m to 64+ m |
| Domains | 12 3D sources, plus 2D detection and counting data for direct-prompt supervision | 8 in-domain sources plus 2 unseen ones (ScanNet 1,561 and Argoverse 2 949 queries) |
| Query families | Appearance, spatial relations, ordering, intent, multi-hop, set composition | Spatial 5,026 · Intent 4,617 · Zero-target 3,788 · Composition 2,947 · Appearance 993 |
| Verification | Independent VLM set-of-mark check; negatives re-checked on the raw image | Five trained reviewers, multiple rounds |

## 🏆 Results at a Glance

> **One general model leads both free-form 3D grounding and standard 3D detection.** Full tables, ablations, and qualitative comparisons are on the [project page](https://polyu-vclab.github.io/WorldGround3D-page/#results).

| Benchmark | Setting | Metric | WorldGround3D-2B | vs. best baseline |
|:--|:--|:--:|:--:|:--:|
| **WorldGround3D-Bench** | Free-form queries | ODS ↑ | **56.31** | **+14.3** vs. WildDet3D-Agent |
| WorldGround3D-Bench | Unseen-domain split | ODS ↑ | **52.45** | **+11.9** vs. WildDet3D-Agent |
| WorldGround3D-Bench | Zero-target rejection | Acc. ↑ | **78.0%** | WildDet3D-Agent rejects 12.7% |
| **Omni3D** | Category prompt | AP<sub>3D</sub> ↑ | **35.2** | **+1.0** vs. WildDet3D |
| Omni3D | 2D-box prompt | AP<sub>3D</sub> ↑ | **38.4** | **+2.0** vs. WildDet3D |
| **WildDet3D-Bench** | Category prompt | AP<sub>cd</sub> ↑ | **26.3** | **+3.7** vs. WildDet3D |
| WildDet3D-Bench | 2D-box prompt | AP<sub>cd</sub> ↑ | **31.0** | **+6.2** vs. WildDet3D |
| **Argoverse 2** (zero-shot) | Category prompt | ODS ↑ | **46.5** | **+6.2** vs. WildDet3D |
| **ScanNet** (zero-shot) | Category prompt | ODS ↑ | **55.2** | **+6.3** vs. WildDet3D |

<p align="center">
  <img src="assets/vis-main.jpg" alt="Qualitative results: referring and reasoning queries, dense scenes, and uncalibrated web images" width="100%">
</p>

<p align="center"><sub>Text queries only: a single disambiguated object, complete multi-target sets, 30–44 overlapping instances in one forward pass, and uncalibrated web images with predicted K̂.</sub></p>

## 🚀 Installation

```bash
git clone https://github.com/PolyU-VCLab/WorldGround3D.git
cd WorldGround3D
```

Install a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first, then pick the dependencies for your task:

| Task | Install | Notes |
|:--|:--|:--|
| Inference | `pip install -r inference/requirements.txt` | Transformers 5.15; accelerator kernels optional |
| Training and evaluation | `pip install -r requirements.txt` | Python 3.11+; see the [training guide](docs/TRAINING.md#environment-and-data) for kernels |

## ⚡ Quick Start

The released checkpoint [`VCLab-PolyU/WorldGround3D-2B`](https://huggingface.co/VCLab-PolyU/WorldGround3D-2B) is downloaded on first use.

```bash
python inference/infer_worldground3d.py --image example.jpg \
  --category chair \
  --referring "something I can sit on while working at the desk" \
  --output predictions.json --vis predictions.png
```

```python
from worldground3d import WorldGround3DPredictor

predictor = WorldGround3DPredictor.from_pretrained("VCLab-PolyU/WorldGround3D-2B")
context = predictor.encode_image("example.jpg")          # K is estimated when not given; pass intrinsics=K if known

predictor.detect(context, ["chair", "table"])           # {category: [detections]}
predictor.ground(context, "the monitors visually above the desk")
predictor.visual_prompt(context, [{"type": "point", "coordinates": [520, 610]},
                                  {"type": "bbox", "coordinates": [120, 300, 410, 690]}])
```

The image is encoded once and reused across queries. Every detection carries a score, a 2D box, and a metric 3D box in the OpenCV camera frame (`center_cam`, `dimensions_lwh`, `rotation_cam`, `corners_cam`). See the [inference guide](docs/INFERENCE.md) for all options and the output format.

## 🏋️ Training

Stage 1 trains LoRA and the 3D decoder from the pinned Qwen3.5-2B backbone on a 45.2M-row mixture for one epoch at global batch 1,024. Stage 2 fine-tunes the stage-1 checkpoint on 512,000 pre-selected samples for 2,000 steps at global batch 256. Both recipes use the same data download. [Stage 1 recipe](recipes/main.json) · [Stage 2 recipe](recipes/stage2.json) · [WorldGround3D-Data](https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Data)

```bash
# Single-node, 8 GPUs, 10% ablation recipe
bash scripts/stage1.sh ablation runs/ablation

# Stage 2 from a stage-1 sidecar, one node with 8 GPUs at global batch 256
export GROUNDING_TRAINING_DATA_ROOT=/path/to/data/data_3d
NPROC_PER_NODE=8 MICRO_BSZ=16 GRADIENT_ACCUMULATION=2 bash scripts/stage2.sh stage2 runs/stage2 /path/to/sidecar
```

The `stage2` recipe reads `posttrain/annotations.json` and both indexes from the downloaded dataset. You can also pass `/path/to/data/data_3d/posttrain/annotations.json` directly to the launcher. The optional `posttrain/prepare.py` script reproduces the annotations and indexes from the source lists.

The [training guide](docs/TRAINING.md) covers the model configuration, data recipes, data package, multi-node and cluster launches, and checkpoint export.

## 📈 Evaluation

All benchmarks are read directly from the Parquet files of [WorldGround3D-Bench](https://huggingface.co/datasets/VCLab-PolyU/WorldGround3D-Bench) and downloaded on first use.

```bash
export CHECKPOINT=/path/to/checkpoint
export INTRINSICS=provided                  # or predicted
bash scripts/evaluate.sh worldground3d_bench
bash scripts/evaluate.sh omni3d bbox        # BENCHMARK [text|bbox|point]
bash scripts/evaluate.sh suite              # the standard seven tasks
```

| Benchmark | Prompts | Metrics |
|:--|:--|:--|
| `worldground3d_bench` | `text` | Center-distance AP, ATE, ASE, AOE, ODS by query family and domain, zero-target accuracy |
| `omni3d` | `text`, `bbox`, `point` | 3D IoU AP, overall and six subsets |
| `wilddet3d_bench` | `text`, `bbox`, `point` | Center-distance AP, AP<sub>r</sub>/AP<sub>c</sub>/AP<sub>f</sub> |
| `av2`, `scannet` | `text`, `bbox`, `point` | Center-distance AP, mATE, mASE, mAOE, ODS |

The official scorer additionally needs a pinned [WildDet3D](https://github.com/allenai/WildDet3D) checkout; see [scorer setup](docs/EVALUATION.md#scorer-setup). The [evaluation guide](docs/EVALUATION.md) also covers data caching, point prompts, and cluster submission.

## 📁 Repository Layout

<details>
<summary>Browse the source directories</summary>

```text
WorldGround3D/
├── worldground3d/           # Public inference API: predictor, visualization
├── inference/               # Inference CLI and its requirements
├── vlmdet3d_vl/             # Model, data pipeline, and box geometry contract
├── vlmdet3d/                # Distributed training engine: parallel context, optimizer, checkpointing
├── configs/                 # Training runtime (base.py, stage1.py, stage2.py) and model presets
├── recipes/                 # Training data mixtures and category pools
├── evalkit/                 # Benchmark registry, download, inference adapters, and scorers
├── scripts/                 # Training, evaluation, and cluster launchers
├── tools/                   # Recipe check, inference, evaluation, and accelerator utilities
├── docs/                    # Inference, training, evaluation, and geometry guides
├── assets/                  # README figures
└── train.py                 # Training entry point
```

</details>

## 📖 Citation

```bibtex
@article{worldground3d2026,
  title   = {{WorldGround3D}: Any-Prompt Monocular 3D Grounding in the Wild},
  author  = {Wang, Shihao and Qi, Zhiyuan and Wei, Xinyu and Guo, Yanjun and
             Wang, Pengfei and Liu, Xuyang and Yu, Zhiding and Zhang, Lei},
  journal = {arXiv preprint arXiv:2612.11709},
  year    = {2026}
}
```

## 🙏 Acknowledgement

WorldGround3D builds on [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B), and its evaluation follows the [Omni3D](https://github.com/facebookresearch/omni3d) protocol and uses the official [WildDet3D](https://github.com/allenai/WildDet3D) scorer. The training engine derives from several open-source projects listed in [NOTICE](NOTICE). We thank all of these teams.

## 📜 License

The code is released under the [Apache License 2.0](LICENSE); third-party components keep their own licenses, recorded in [NOTICE](NOTICE). The model weights are released under the license on the [Hugging Face model page](https://huggingface.co/VCLab-PolyU/WorldGround3D-2B).

<p align="center">
  <img src="https://img.shields.io/badge/The%20Hong%20Kong%20Polytechnic%20University-Visual%20Computing%20Lab-8b1c2c.svg" alt="PolyU Visual Computing Lab">
</p>
