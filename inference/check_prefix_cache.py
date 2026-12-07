#!/usr/bin/env python3
# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Check that image-prefix cache reuse matches independent full forward passes.

    python inference/check_prefix_cache.py --image examples/scene.jpg --intrinsics examples/scene_K.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from worldground3d import WorldGround3DPredictor
from worldground3d.predictor import DEFAULT_MODEL_ID

CHECKOUT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = str(CHECKOUT) if (CHECKOUT / "worldground3d_config.json").is_file() else DEFAULT_MODEL_ID


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--image", required=True)
    parser.add_argument("--intrinsics", default=None)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    args = parser.parse_args()

    predictor = WorldGround3DPredictor.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    queries = [
        "chair", "table", "lamp", "bottle", "sofa",
        {"referring": "the object closest to the camera"},
        {"visual_prompts": [{"type": "bbox", "coordinates": [300, 400, 600, 800]},
                            {"type": "point", "coordinates": [500, 500]}]},
    ]
    context = predictor.encode_image(args.image, intrinsics=args.intrinsics)
    timings = {}
    outputs = {}
    for name, cached in (("cached", True), ("reference", False)):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        outputs[name] = predictor.predict(context, queries, score_threshold=0.0, top_k=20,
                                          use_prefix_cache=cached, return_raw=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings[name] = time.perf_counter() - start

    worst = 0.0
    for cached, reference in zip(outputs["cached"], outputs["reference"]):
        a = _raw_arrays(cached["raw"])
        b = _raw_arrays(reference["raw"])
        score_diff = float(np.nanmax(np.abs(a["score"] - b["score"])))
        center_diff = float(np.nanmax(np.abs(a["center"] - b["center"])))
        worst = max(worst, score_diff)
        print(f"{cached['query'][:40]:40s} max|d score|={score_diff:.2e}  max|d center|={center_diff:.2e} m")
    print(f"prefix-cached: {timings['cached']:.3f}s   per-query reference: {timings['reference']:.3f}s")
    tolerance = 2e-2 if args.dtype == "bfloat16" else 1e-4
    print("PASS" if worst <= tolerance else f"FAIL (tolerance {tolerance:g})")


def _raw_arrays(record):
    rows = [item for item in record["raw_query_decisions"] if item["valid"]]
    score = np.array([np.nan if item["score"] is None else item["score"] for item in rows], dtype=np.float64)
    center = np.array([item.get("center_cam", [np.nan] * 3) for item in rows], dtype=np.float64)
    return {"score": score, "center": center}


if __name__ == "__main__":
    main()
