"""WorldGround3D-Bench box contract (local_xyz_lwh_v1) and the legacy scorer boundary.

Dataset GT is LWH; the pinned WildDet scorer uses WHL dimensions with a
local-LHW rotation. scorer_box and official_annotation_to_scorer are the only
conversions between them. Mirrors geometry.py in the HF dataset repository.
"""
from __future__ import annotations

import copy

import numpy as np

from vlmdet3d_vl.worldground3d_geometry import (BOX_CONVENTION, corners_from_lwh, legacy_model_to_lwh,
                                                lwh_to_legacy_model, matrix_to_rpy, rpy_to_matrix)

PROTOCOL = "worldground3d-local-xyz-lwh-v1"
GEOMETRY_TOLERANCE = 2e-4
# WildDet IoU requires its historical vertex order, not the training order.
SCORER_CORNER_SIGNS = np.array(((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                                (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)), dtype=np.float64)


def validate_box(box):
    if box.get("box_convention") != BOX_CONVENTION:
        raise ValueError("Explicit local_xyz_lwh_v1 box convention required")
    c = np.asarray(box["center_cam_xyz"], dtype=float)
    d = np.asarray(box["dimensions_lwh_m"], dtype=float)
    r = np.asarray(box["rotation_cam_3x3"], dtype=float).reshape(3, 3)
    if c.shape != (3,) or d.shape != (3,) or not np.isfinite([*c, *d, *r.flat]).all() or (d <= 0).any():
        raise ValueError("Invalid metric box dimensions/center/rotation")
    if not np.array_equal(d, box["dimensions_xyz_m"]):
        raise ValueError("XYZ must equal LWH")
    if not np.array_equal(d[[1, 2, 0]], box["dimensions_whl"]):
        raise ValueError("WHL alias mismatch")
    if abs(np.linalg.det(r) - 1) > GEOMETRY_TOLERANCE or np.max(abs(r.T @ r - np.eye(3))) > GEOMETRY_TOLERANCE:
        raise ValueError("Rotation must be in SO(3)")
    actual = np.asarray(box["corners3d_cam_8x3"]).reshape(8, 3)
    if not np.isfinite(actual).all() or np.max(abs(actual - corners_from_lwh(c, d, r))) > 1e-5:
        raise ValueError("GT corners do not match LWH pose / canonical vertex order")
    return c, d, r


def make_box(center, dimensions_lwh, rotation_lwh):
    c, d, r = (np.asarray(x, dtype=float) for x in (center, dimensions_lwh, rotation_lwh))
    r = r.reshape(3, 3)
    box = dict(box_convention=BOX_CONVENTION, center_cam_xyz=c.tolist(),
               dimensions_xyz_m=d.tolist(), dimensions_lwh_m=d.tolist(), dimensions_whl=d[[1, 2, 0]].tolist(),
               rotation_cam_3x3=r.reshape(-1).tolist(), rotation_rpy_rad=matrix_to_rpy(r).tolist(),
               corners3d_cam_8x3=corners_from_lwh(c, d, r).reshape(-1).tolist())
    validate_box(box)
    return box


def scorer_box(box):
    c, d, r = validate_box(box)
    whl, legacy_r = lwh_to_legacy_model(d, r)
    return dict(center_cam=c.tolist(), dimensions=whl.tolist(), R_cam=legacy_r.tolist(),
                bbox3D=((SCORER_CORNER_SIGNS * whl[[2, 1, 0]] / 2) @ legacy_r.T + c).tolist(), depth=float(c[2]))


def prediction_box(prediction, convention):
    """Require an explicit prediction contract; never infer it from dimensions."""
    if convention == BOX_CONVENTION:
        p = prediction.get("box_lwh", prediction)
        center = p.get("center_cam_xyz", p.get("center_cam_m", p.get("center_cam")))
        dims = p.get("dimensions_lwh_m", p.get("dimensions_lwh", p.get("dimensions_xyz_m")))
        rotation = p.get("rotation_cam_3x3", p.get("rotation_cam", p.get("R_cam")))
        if dims is None or rotation is None or center is None:
            raise ValueError("LWH predictions need center, dimensions_lwh_m, and LWH rotation matrix")
        return make_box(center, dims, rotation)
    if convention != "legacy_whl_lhw":
        raise ValueError("Unknown prediction convention")
    r = prediction.get("R_cam")
    if r is None:
        if "rotation_sincos" not in prediction:
            raise ValueError("Legacy predictions need R_cam or rotation_sincos")
        sc = np.asarray(prediction["rotation_sincos"]).reshape(3, 2) * 2 - 1
        if not np.isfinite(sc).all() or (np.linalg.norm(sc, axis=1) < 1e-8).any():
            raise ValueError("Invalid legacy sin/cos prediction")
        r = rpy_to_matrix(np.arctan2(sc[:, 0], sc[:, 1]))
    d, r = legacy_model_to_lwh(prediction["dimensions"], r)
    return make_box(prediction["center_cam"], d, r)


def official_box(ann):
    """LWH box dict from an official-annotation entry."""
    return dict(box_convention=ann["box_convention"], center_cam_xyz=ann["center_cam"],
                dimensions_lwh_m=ann["dimensions_lwh_m"], dimensions_xyz_m=ann["dimensions_xyz_m"],
                dimensions_whl=ann["dimensions_whl_m"], rotation_cam_3x3=np.asarray(ann["R_cam"]).reshape(-1),
                corners3d_cam_8x3=np.asarray(ann["bbox3D_cam"]).reshape(-1))


def official_annotation_to_scorer(ann):
    if ann.get("box_convention") != BOX_CONVENTION:
        raise ValueError("Expected versioned LWH annotation; refusing unmarked GT")
    a = copy.deepcopy(ann)
    if not a["geometry_valid"]:
        # Retain original invalid placeholders for the official ignore/filter path.
        a.update(a["source_geometry"])
        a.update(valid3D=False, ignore3D=1)
    else:
        g = scorer_box(official_box(a))
        a.update(g)
        a["bbox3D_cam"] = g["bbox3D"]
    for key in ("box_convention", "source_geometry", "geometry_migration", "geometry_valid",
                "dimensions_lwh_m", "dimensions_xyz_m", "dimensions_whl_m", "rotation_rpy_rad"):
        a.pop(key, None)
    return a
