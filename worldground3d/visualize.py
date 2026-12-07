# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
"""Draw WorldGround3D predictions as projected 3D cuboids on the source image."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PALETTE = (
    (196, 30, 58), (31, 119, 180), (44, 160, 44), (255, 127, 14), (148, 103, 189),
    (23, 190, 207), (227, 119, 194), (188, 189, 34), (140, 86, 75), (127, 127, 127),
)
# Corners 0-3 lie on the +height face and 4-7 on the -height face (see boxes.CORNER_SIGNS).
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
FRONT_EDGES = ((0, 1), (1, 5), (5, 4), (4, 0))
NEAR_PLANE_M = 0.05
MAX_LABEL_CHARS = 24


def draw_detections(
    image: Image.Image,
    results: Sequence[Mapping[str, Any]],
    *,
    line_width: int | None = None,
    draw_2d: bool = False,
    show_labels: bool = True,
    draw_surface: bool = True,
) -> Image.Image:
    """Overlay every detection of ``predictor.predict(...)`` results; one color per query.

    Detections decoded with ``surface_grid`` also show their on-object surface points,
    shaded from light (near) to dark (far) within each object.
    """

    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width = line_width or max(2, round(max(canvas.size) / 400))
    font = _font(max(12, round(max(canvas.size) / 60)))
    for query_index, result in enumerate(results):
        color = PALETTE[query_index % len(PALETTE)]
        K = np.asarray(result["intrinsics"], dtype=np.float64)
        for detection in result["detections"]:
            corners = detection.get("corners_cam")
            if draw_2d and detection.get("box2d_xyxy") is not None:
                draw.rectangle(detection["box2d_xyxy"], outline=color, width=max(1, width // 2))
            if draw_surface and detection.get("surface_points_cam"):
                _draw_surface(draw, detection, K, color, width)
            if corners is None:
                continue
            corners = np.asarray(corners, dtype=np.float64)
            for a, b in EDGES:
                segment = _project_segment(corners[a], corners[b], K)
                if segment is not None:
                    edge_width = width * 2 if (a, b) in FRONT_EDGES or (b, a) in FRONT_EDGES else width
                    draw.line(segment, fill=color, width=edge_width)
            if show_labels:
                anchor = _label_anchor(corners, K)
                if anchor is not None:
                    depth = float(detection["center_cam"][2])
                    name = result["query"] if result["type"] != "visual" else f"prompt {detection['prompt_index']}"
                    if len(name) > MAX_LABEL_CHARS:
                        name = name[:MAX_LABEL_CHARS - 1].rstrip() + "…"
                    _label(draw, anchor, f"{name} {detection['score']:.2f} | {depth:.1f} m", color, font)
    return canvas


def _draw_surface(draw: ImageDraw.ImageDraw, detection: Mapping[str, Any], K: np.ndarray, color, width: int) -> None:
    points = np.asarray(detection["surface_points_cam"], dtype=np.float64)
    keep = np.asarray(detection.get("surface_in_box", [True] * len(points)), dtype=bool)
    keep &= points[:, 2] >= NEAR_PLANE_M
    if not keep.any():
        return
    points = points[keep]
    depth = points[:, 2]
    near = (depth - depth.min()) / max(float(np.ptp(depth)), 1e-6)
    radius = max(2.0, width * 1.1)
    for point, t in sorted(zip(points, near), key=lambda pair: -pair[0][2]):
        u, v = _project(point, K)
        shade = tuple(int(round(c + (255 - c) * 0.55 * (1.0 - t))) for c in color)
        draw.ellipse((u - radius, v - radius, u + radius, v + radius), fill=shade, outline=(255, 255, 255))


def _project_segment(p: np.ndarray, q: np.ndarray, K: np.ndarray):
    if p[2] < NEAR_PLANE_M and q[2] < NEAR_PLANE_M:
        return None
    if p[2] < NEAR_PLANE_M or q[2] < NEAR_PLANE_M:
        t = (NEAR_PLANE_M - p[2]) / (q[2] - p[2])
        clipped = p + t * (q - p)
        p, q = (clipped, q) if p[2] < NEAR_PLANE_M else (p, clipped)
    return [tuple(_project(p, K)), tuple(_project(q, K))]


def _project(point: np.ndarray, K: np.ndarray) -> np.ndarray:
    uvw = K @ point
    return uvw[:2] / uvw[2]


def _label_anchor(corners: np.ndarray, K: np.ndarray):
    visible = corners[corners[:, 2] >= NEAR_PLANE_M]
    if len(visible) == 0:
        return None
    uv = np.stack([_project(point, K) for point in visible])
    return float(uv[:, 0].min()), float(uv[:, 1].min())


def _label(draw: ImageDraw.ImageDraw, xy, text: str, color, font) -> None:
    x, y = xy
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    height = bottom - top + 6
    y = max(0.0, y - height)
    draw.rectangle((x, y, x + right - left + 8, y + height), fill=color)
    draw.text((x + 4, y + 3 - top), text, fill=(255, 255, 255), font=font)


def _font(size: int):
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


__all__ = ["draw_detections"]
