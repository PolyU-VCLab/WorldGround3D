from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from .benchmarks import fingerprint
from .catalog import EvalCatalog
from .omni3d import EXPECTED_OMNI3D_QUERIES, query_categories
from .parquet import assigned_shards, decode_rgb_bytes, iter_shard_rows


INFERENCE_SCHEMA = "worldground3d-evalkit-hf-omni3d-predictions"
INFERENCE_COLUMNS = (
    "source_image_id",
    "width",
    "height",
    "intrinsics_3x3",
    "objects",
    "image",
)


def preprocessing_identity(policy: str) -> str:
    return {
        "full_frame": "full_frame_letterbox_1024",
    }[policy]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-protocol", help="Bench/AV2/ScanNet protocol.json from evalkit.native")
    parser.add_argument("--sidecar", required=True)
    parser.add_argument("--data-root", dest="hf_root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--visual-query-mode", choices=("independent", "joint"), default="independent")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--prompt-mode", choices=("category", "box", "point"), default="category")
    parser.add_argument("--intrinsics-mode", choices=("provided", "predicted"), default="provided")
    parser.add_argument("--min-pixels", type=int, default=262144)
    parser.add_argument("--max-pixels", type=int, default=4194304)
    parser.add_argument(
        "--augmentation-policy",
        choices=("full_frame",),
        default="full_frame",
    )
    parser.add_argument("--pixel-budget", type=int, default=1024 * 1024)
    parser.add_argument("--aspect-ratio-min", type=float, default=0.5)
    parser.add_argument("--aspect-ratio-max", type=float, default=2.0)
    parser.add_argument("--resize-canvas", type=int, default=1024)
    parser.add_argument("--resize-scale", type=float, default=1.0)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--max-images-per-rank", type=int, default=0)
    parser.add_argument("--local-rank", type=int, default=int(os.environ.get("LOCAL_RANK", "0")))
    parser.add_argument("--distributed-timeout-seconds", type=int, default=1800)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _validate_args(args)
    torch, dist = _torch_modules()
    rank, world_size, local_rank = _init_distributed(
        torch, dist, args.local_rank, args.distributed_timeout_seconds
    )
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    catalog = EvalCatalog.load(args.hf_root)
    native = None
    if args.native_protocol:
        native = json.loads(Path(args.native_protocol).read_text())
        if fingerprint(catalog.manifest_path) != native["hf_manifest_fingerprint"]:
            raise ValueError("Native protocol belongs to a different HF manifest")
        specs = tuple(s for s in catalog.specs() if s.config_name == native["config"])
        if len(specs) != 1:
            raise ValueError("Native config not found in catalog")
    else:
        specs = catalog.specs(protocol="omni3d_wilddet3d_ap")
    sidecar = Path(args.sidecar).expanduser().resolve()
    output = Path(args.out_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    state = _run_state(args, sidecar=sidecar, catalog=catalog, world_size=world_size)
    if native is not None:
        state["native_protocol_fingerprint"] = fingerprint(args.native_protocol)
        state["native_config"] = native["config"]
    _establish_state(output, state, rank=rank, dist=dist)

    from vlmdet3d_vl.model.worldground3d.inference import load_worldground3d_for_inference

    load_started = time.perf_counter()
    model = load_worldground3d_for_inference(
        sidecar,
        torch_dtype=getattr(torch, args.dtype),
        device=device,
    )
    processor = model.qwen.processor
    if processor is None:
        raise RuntimeError("loaded WorldGround3D sidecar has no Qwen AutoProcessor")
    print(
        json.dumps(
            {
                "event": "model_loaded",
                "rank": rank,
                "world_size": world_size,
                "device": str(device),
                "seconds": time.perf_counter() - load_started,
            }
        ),
        flush=True,
    )

    rank_dir = output / f"rank_{rank:03d}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    completed_images = 0
    completed_queries = 0
    started = time.perf_counter()
    for spec, shard_index, path in assigned_shards(
        specs, rank=rank, world_size=world_size
    ):
        stem = f"{spec.config_name}__{shard_index:05d}"
        records_path = rank_dir / f"{stem}.jsonl"
        done_path = rank_dir / f"{stem}.DONE"
        if _marker_complete(done_path):
            completed_queries += _count_nonempty_lines(records_path)
            continue
        temporary = records_path.with_name(f".{records_path.name}.tmp")
        shard_images = 0
        shard_queries = 0
        with temporary.open("w", encoding="utf-8") as handle:
            for _locator, row in iter_shard_rows(
                spec,
                shard_index,
                path,
                columns=INFERENCE_COLUMNS,
                batch_size=8,
            ):
                if (
                    args.max_images_per_rank > 0
                    and completed_images >= args.max_images_per_rank
                ):
                    break
                categories = (tuple(native["queries"][str(row["source_image_id"])]) if native is not None
                              else query_categories(row, subset=spec.subset))
                completed_images += 1
                shard_images += 1
                if not categories:
                    continue
                image = decode_rgb_bytes(row["image"])
                expected_size = (int(row["width"]), int(row["height"]))
                if tuple(image.size) != expected_size:
                    raise ValueError(
                        f"{spec.config_name}:{row['source_image_id']} RGB size "
                        f"{tuple(image.size)} != metadata {expected_size}"
                    )
                camera = (_matrix3x3(row["intrinsics_3x3"], torch=torch)
                          if args.intrinsics_mode == "provided" else torch.eye(3))
                if args.prompt_mode in ('box', 'point'):
                    from .visual import boxes_by_category, run_visual_query_batch
                    visual_boxes = boxes_by_category(row, categories, native)
                category_stride = len(categories) if args.prompt_mode in ("box", "point") and args.visual_query_mode == "joint" else args.batch_size
                for offset in range(0, len(categories), category_stride):
                    category_batch = categories[offset : offset + category_stride]
                    runner = run_visual_query_batch if args.prompt_mode in ("box", "point") else _run_query_batch
                    extra = dict(boxes=visual_boxes, batch_size=args.batch_size, query_mode=args.visual_query_mode, prompt_type=args.prompt_mode) if args.prompt_mode in ("box", "point") else {}
                    records = runner(
                        **extra,
                        model=model,
                        processor=processor,
                        image=image,
                        categories=[native["prompt_aliases"].get(c,c) for c in category_batch] if native and args.prompt_mode == "category" else category_batch,
                        camera=camera,
                        intrinsics_mode=args.intrinsics_mode,
                        image_id=str(row["source_image_id"]),
                        subset=spec.config_name if native else spec.subset,
                        device=device,
                        min_pixels=args.min_pixels,
                        max_pixels=args.max_pixels,
                        resize_canvas=args.resize_canvas,
                        resize_scale=args.resize_scale,
                        augmentation_policy=args.augmentation_policy,
                        pixel_budget=args.pixel_budget,
                        aspect_ratio_min=args.aspect_ratio_min,
                        aspect_ratio_max=args.aspect_ratio_max,
                        top_k=args.top_k,
                        torch=torch,
                    )
                    for category, record in zip(category_batch, records):
                        record["category"] = category
                        handle.write(
                            json.dumps(
                                record,
                                ensure_ascii=False,
                                allow_nan=False,
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                    handle.flush()
                    shard_queries += len(records)
                    completed_queries += len(records)
                    if args.progress_every and completed_queries % args.progress_every < len(records):
                        print(
                            json.dumps(
                                {
                                    "event": "inference_progress",
                                    "rank": rank,
                                    "images": completed_images,
                                    "queries": completed_queries,
                                    "config": spec.config_name,
                                    "shard": shard_index,
                                }
                            ),
                            flush=True,
                        )
                image.close()
        os.replace(temporary, records_path)
        done_path.write_text("complete\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "event": "shard_complete",
                    "rank": rank,
                    "config": spec.config_name,
                    "shard": shard_index,
                    "images": shard_images,
                    "queries": shard_queries,
                }
            ),
            flush=True,
        )
        if args.max_images_per_rank > 0 and completed_images >= args.max_images_per_rank:
            break

    rank_summary = {
        "rank": rank,
        "world_size": world_size,
        "images": completed_images,
        "queries": completed_queries,
        "seconds": time.perf_counter() - started,
    }
    _atomic_json(rank_dir / "summary.json", rank_summary)
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        merged = _merge_predictions(
            output,
            world_size=world_size,
            full_scope=args.max_images_per_rank == 0,
            expected_queries=native["query_count"] if native else EXPECTED_OMNI3D_QUERIES,
            augmentation_policy=args.augmentation_policy,
        )
        _atomic_json(output / "inference_summary.json", {**state, **merged})
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def _run_query_batch(
    *,
    model: Any,
    processor: Any,
    image: Any,
    categories: Sequence[str],
    camera: Any,
    image_id: str,
    subset: str,
    device: Any,
    min_pixels: int,
    max_pixels: int,
    resize_canvas: int,
    resize_scale: float,
    augmentation_policy: str,
    pixel_budget: int,
    aspect_ratio_min: float,
    aspect_ratio_max: float,
    top_k: int,
    torch: Any,
    intrinsics_mode: str = "provided",
    visual_prompt_lists: Any = None,
) -> list[dict[str, Any]]:
    from .predictions import _compact_ap_record
    from tools.infer_worldground3d import (
        _move_to_device,
        _restore_prediction_pixel_coordinates,
        prepare_inference_sample,
    )
    from vlmdet3d_vl.data.worldground3d_inputs import collate_worldground3d_samples
    from vlmdet3d_vl.model.worldground3d.inference import predict_worldground3d, serialize_worldground3d_predictions

    samples = [
        prepare_inference_sample(
            processor=processor,
            image=image,
            category=category,
            visual_prompts=visual_prompt_lists[i] if visual_prompt_lists is not None else None,
            intrinsics=camera,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            resize_scale=resize_scale,
            augmentation_policy=augmentation_policy,
            pixel_budget=pixel_budget,
            aspect_ratio_min=aspect_ratio_min,
            aspect_ratio_max=aspect_ratio_max,
        )
        for i, category in enumerate(categories)
    ]
    batch = collate_worldground3d_samples(samples)
    payload = _move_to_device(batch.to_dict(), device)
    _apply_intrinsics_mode(payload, intrinsics_mode)
    outputs = predict_worldground3d(model, batch=payload)
    serialized = serialize_worldground3d_predictions(outputs, categories, top_k=top_k)
    if visual_prompt_lists is not None:
        for prompts, result in zip(visual_prompt_lists, serialized):
            indices = [item['query_index'] for item in result['geometry_predictions']]
            if indices != list(range(len(prompts))):
                raise ValueError(f'Visual output/prompt correspondence mismatch: {indices}, prompts={len(prompts)}')
    records = []
    source_size = tuple(int(value) for value in image.size)
    from vlmdet3d_vl.data.rgb_intrinsics_resize import worldground3d_resize_crop_pad_transform
    resize_transform = worldground3d_resize_crop_pad_transform(
        source_size_wh=source_size,output_size_wh=(1024,1024),resize_scale=1.0
    ) if augmentation_policy == 'full_frame' else None
    for category, sample, result in zip(categories, samples, serialized):
        model_size = tuple(
            int(value)
            for value in torch.as_tensor(sample.image_size).reshape(-1).tolist()
        )
        _restore_prediction_pixel_coordinates(
            result,
            model_size_wh=model_size,
            source_size_wh=source_size,
            resize_transform=resize_transform,
        )
        records.append(
            _compact_ap_record(
                {
                    "index": -1,
                    "sub_dataset": subset,
                    "image_id": image_id,
                    "category": category,
                },
                result,
            )
        )
    return records


def _apply_intrinsics_mode(payload: dict[str, Any], mode: str) -> None:
    if mode == "predicted":
        # No calibration enters the network. The existing evaluation-only
        # missing-K path decodes geometry with predicted K.
        payload["K"] = None
        payload["input_camera_intrinsics_mask"].fill_(False)
    elif mode != "provided":
        raise ValueError(f"Unknown intrinsics mode: {mode}")


def _merge_predictions(
    output: Path, *, world_size: int, full_scope: bool, expected_queries: int = EXPECTED_OMNI3D_QUERIES,
    augmentation_policy: str = "full_frame",
) -> dict[str, Any]:
    destination = output / "predictions.jsonl"
    temporary = destination.with_name(f".{destination.name}.tmp")
    query_count = 0
    with temporary.open("wb") as target:
        for rank in range(world_size):
            rank_dir = output / f"rank_{rank:03d}"
            for source in sorted(rank_dir.glob("*.jsonl")):
                with source.open("rb") as handle:
                    for line in handle:
                        if line.strip():
                            target.write(line)
                            query_count += 1
    if full_scope and query_count != expected_queries:
        temporary.unlink(missing_ok=True)
        raise ValueError(
            f"merged queries {query_count} != {expected_queries}"
        )
    os.replace(temporary, destination)
    return {
        "schema": INFERENCE_SCHEMA,
        "preprocessing": preprocessing_identity(augmentation_policy),
        "scope": "full" if full_scope else "sampled",
        "queries": query_count,
        "predictions": str(destination),
    }


def _run_state(
    args: argparse.Namespace, *, sidecar: Path, catalog: EvalCatalog, world_size: int
) -> dict[str, Any]:
    weight = sidecar / "worldground3d.safetensors"
    if not weight.is_file():
        weight = sidecar / "worldground3d.bin"
    if not weight.is_file():
        raise FileNotFoundError(f"WorldGround3D sidecar weights missing: {sidecar}")
    manifest = catalog.manifest_path
    return {
        "schema": INFERENCE_SCHEMA,
        "preprocessing": preprocessing_identity(args.augmentation_policy),
        "sidecar": str(sidecar),
        "sidecar_weight_size": weight.stat().st_size,
        "sidecar_manifest_fingerprint": fingerprint(sidecar / "worldground3d_manifest.json"),
        "hf_root": str(catalog.root),
        "hf_manifest_fingerprint": fingerprint(manifest),
        "world_size": world_size,
        "intrinsics_mode": args.intrinsics_mode,
        "prompt_mode": args.prompt_mode,
        **({"visual_query_mode": args.visual_query_mode, "visual_prompts_per_query_max": 100} if args.visual_query_mode != "independent" else {}),
        "batch_size": args.batch_size,
        "top_k": args.top_k,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "resize_canvas": args.resize_canvas,
        "resize_scale": args.resize_scale,
        "augmentation_policy": args.augmentation_policy,
        "pixel_budget": args.pixel_budget,
        "aspect_ratio_min": args.aspect_ratio_min,
        "aspect_ratio_max": args.aspect_ratio_max,
        "dtype": args.dtype,
        "seed": args.seed,
        "max_images_per_rank": args.max_images_per_rank,
    }


def _establish_state(output: Path, state: Mapping[str, Any], *, rank: int, dist: Any) -> None:
    path = output / "run_state.json"
    if rank == 0:
        if path.exists():
            actual = json.loads(path.read_text(encoding="utf-8"))
            if actual != state:
                differing = sorted(
                    key for key in set(actual) | set(state) if actual.get(key) != state.get(key)
                )
                raise RuntimeError(f"evaluation resume state differs: {differing}")
        else:
            _atomic_json(path, state)
    if dist.is_initialized():
        dist.barrier()


def _init_distributed(torch: Any, dist: Any, local_rank: int, timeout_seconds: int) -> tuple[int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo",
            timeout=timedelta(seconds=timeout_seconds),
        )
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size(), local_rank
    return rank, world_size, local_rank


def _torch_modules() -> tuple[Any, Any]:
    try:
        import torch
        import torch.distributed as dist
    except ImportError as error:
        raise RuntimeError("WorldGround3D evaluation requires PyTorch") from error
    return torch, dist


def _matrix3x3(values: Any, *, torch: Any) -> Any:
    tensor = torch.as_tensor(values, dtype=torch.float32)
    if tensor.numel() != 9:
        raise ValueError("intrinsics_3x3 must contain nine values")
    return tensor.reshape(3, 3)


def _validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0 or args.top_k <= 0:
        raise ValueError("batch size and top-k must be positive")
    if args.min_pixels <= 0 or args.max_pixels < args.min_pixels:
        raise ValueError("invalid image pixel budget")
    if args.resize_canvas <= 0 or args.resize_canvas % 32:
        raise ValueError("resize canvas must be positive and divisible by 32")
    if args.resize_scale != 1.0:
        raise ValueError("Evaluation forbids crop/scale augmentation; resize-scale must be 1")
    if args.pixel_budget <= 0:
        raise ValueError("pixel budget must be positive")
    if not 0.0 < args.aspect_ratio_min <= args.aspect_ratio_max:
        raise ValueError("invalid aspect ratio range")
    if args.max_images_per_rank < 0:
        raise ValueError("max images per rank must be non-negative")


def _count_nonempty_lines(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as handle:
        return sum(bool(line.strip()) for line in handle)


def _marker_complete(path: Path) -> bool:
    return path.is_file() and path.read_text(encoding="utf-8").strip() == "complete"


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


if __name__ == "__main__":
    main()
