"""Versioned cuboid axis contracts. NumPy only; usable by CPU data tools.

LWH v1: camera XYZ is right/down/forward; local XYZ is length/width/height.
R_cam maps local column vectors to camera coordinates. Angles are radians,
ordered roll/pitch/yaw, with R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
No gravity alignment, dimension sorting, or semantic heading is inferred.
"""
from __future__ import annotations

import numpy as np

BOX_CONVENTION = "local_xyz_lwh_v1"
CORNER_SIGNS = np.array(((1, 1, 1), (1, -1, 1), (-1, -1, 1), (-1, 1, 1),
                         (1, 1, -1), (1, -1, -1), (-1, -1, -1), (-1, 1, -1)), dtype=np.float64)
OMNI_SOURCES = frozenset(("arkitscenes", "hypersim", "kitti", "nuscenes", "objectron", "sunrgbd"))
WHL_SOURCES = frozenset(("3eed", "ca1m", "coda", "embodiedscan_3rscan",
    "embodiedscan_arkitscenes", "embodiedscan_matterport3d", "foundationpose_synthetic", "waymo", "wilddet3d"))
TWO_D_SOURCES = frozenset(("object365", "openimages_v6"))


def old_package_to_lwh(source, dimensions, rotations):
    """Convert the audited revision-2 package, not arbitrary source files.

    Omni: old local [L,H,W] -> [L,W,-H]. Other 3D: old local
    [W,H,L] -> [L,-W,-H]. Both are proper basis changes, and retain
    the physical cuboid. The old package has already transformed raw axes;
    source_local_axes in provenance must NOT be applied a second time.
    """
    d, r = np.asarray(dimensions), np.asarray(rotations)
    if source in OMNI_SOURCES:
        order, signs = [0, 2, 1], [1, 1, -1]
    elif source in WHL_SOURCES:
        order, signs = [2, 0, 1], [1, -1, -1]
    else:
        raise ValueError(f"No audited revision-2 3D axis mapping for {source!r}")
    return d[..., order], r[..., :, order] * np.asarray(signs)


def lwh_to_legacy_model(dimensions, rotations):
    """Return historical WHL storage and its paired local-LHW rotation.

    Old checkpoints/evaluators use local [L,H,W]. This boundary conversion
    keeps their shape/serialization contract without discarding full pose.
    """
    d, r = np.asarray(dimensions), np.asarray(rotations)
    return d[..., [1, 2, 0]], r[..., :, [0, 2, 1]] * np.array([1, -1, 1])


def legacy_model_to_lwh(dimensions_whl, rotations):
    d, r = np.asarray(dimensions_whl), np.asarray(rotations)
    return d[..., [2, 0, 1]], r[..., :, [0, 2, 1]] * np.array([1, 1, -1])


def instance_to_legacy_model(instance):
    d = np.asarray(instance["dimensions_xyz_m"], dtype=np.float32)
    r = np.asarray(instance["rotation_cam"], dtype=np.float32)
    convention = instance.get("box_convention")
    if convention == BOX_CONVENTION:
        lwh = np.asarray(instance["dimensions_lwh_m"], dtype=np.float32)
        if not np.array_equal(d, lwh):
            raise ValueError("LWH and XYZ axis lengths disagree")
        d, r = lwh_to_legacy_model(d, r)
        return d.astype(np.float32), r.astype(np.float32)
    if convention not in (None, "local_xyz_whl"):
        raise ValueError(f"Unsupported box convention: {convention!r}")
    return d[..., [2, 1, 0]], r


def corners_from_lwh(center, dimensions, rotation):
    d, r, c = np.asarray(dimensions), np.asarray(rotation), np.asarray(center)
    return (CORNER_SIGNS * d[..., None, :] / 2) @ np.swapaxes(r, -1, -2) + c[..., None, :]


def matrix_to_rpy(rotation):
    """ZYX factorization; pitch in [-pi/2,pi/2], roll/yaw in [-pi,pi].

    At gimbal lock choose roll=0 deterministically. R remains authoritative.
    """
    r = np.asarray(rotation, dtype=np.float64)
    cp = np.hypot(r[..., 0, 0], r[..., 1, 0])
    pitch = np.arctan2(-r[..., 2, 0], cp)
    roll = np.where(cp > 1e-10, np.arctan2(r[..., 2, 1], r[..., 2, 2]), 0.)
    yaw = np.where(cp > 1e-10, np.arctan2(r[..., 1, 0], r[..., 0, 0]),
                   np.arctan2(-r[..., 0, 1], r[..., 1, 1]))
    return np.stack((roll, pitch, yaw), axis=-1)


def rpy_to_matrix(rpy):
    a = np.asarray(rpy, dtype=np.float64)
    sr, sp, sy = np.moveaxis(np.sin(a), -1, 0)
    cr, cp, cy = np.moveaxis(np.cos(a), -1, 0)
    return np.stack((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr,
                     sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr,
                     -sp, cp*sr, cp*cr), axis=-1).reshape(a.shape[:-1]+(3, 3))
