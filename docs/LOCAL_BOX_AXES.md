# Local XYZ = length, width, height

The `worldground3d_local_xyz_lwh_v1_20261024` data release uses format revision 3
and `box_convention=local_xyz_lwh_v1`. Category, visual prompt, referring,
and instruction tasks reference the same migrated instance annotations.

## Authoritative geometry

* Camera coordinates remain OpenCV: X right, Y down, Z forward; units are metres.
* `center_cam_m` is the geometric box centre, not the bottom centre.
* Object-local X/Y/Z correspond to L/W/H respectively. L is not necessarily
  the longest edge. Object-local Z is not necessarily aligned with gravity.
* `dimensions_xyz_m` and `dimensions_lwh_m` both contain `[L,W,H]`.
* `dimensions_whl_m` now really contains `[W,H,L]`; it is no longer an XYZ alias.
* The columns of `rotation_cam` are the local axes expressed in camera space:
  `p_camera = center_cam_m + rotation_cam @ p_local`.
* `rotation_rpy_rad` is `[roll,pitch,yaw]` in radians, with the explicit
  column-vector factorization `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`. These
  are the Euler factors of the local-to-camera matrix, not a gravity-frame
  vehicle heading. Pitch lies in `[-pi/2,pi/2]`; roll/yaw in `[-pi,pi]`.
  At gimbal lock roll is set to zero. The matrix is authoritative.
* `corners_cam_m` follows `CORNER_SIGNS` in `vlmdet3d_vl/worldground3d_geometry.py`; the 12 edges
  in the packaged decoder remain valid. No corner is a semantic vehicle front.

The convention defines how to interpret a box. It does not claim a unique
semantic front for every category or remove every equivalent parameterization.

## Migration from the audited revision-2 package

The migration accepts the pinned previous PACKAGE.json identity, not arbitrary
raw dataset files. The previous package already applied source conversions:
reapplying a raw `source_local_axes` provenance field would be incorrect.

| Packaged source family | Previous local axis roles | New rotation columns | New dimensions |
| --- | --- | --- | --- |
| ARKitScenes, Hypersim, KITTI, nuScenes, Objectron, SUNRGBD | L,H,W | old X, old Z, minus old Y | old `[0,2,1]` |
| 3EED, CA1M, CODa, EmbodiedScan variants, FoundationPose synthetic, Waymo, WildDet3D | W,H,L | old Z, minus old X, minus old Y | old `[2,0,1]` |
| Objects365, OpenImages | no 3D boxes | no geometry fabricated | no geometry fabricated |

Both changes are proper signed permutations. They preserve the eight camera
space vertices as a set, the centre, volume, and image projection. All full
poses are retained. No dimensions are sorted and no boxes are refitted.
Source-native geometry in provenance is historical evidence and retains its
original convention; it is not an active training target.

Archive names change to `*-lwh-v1.tar`. Annotation indices and byte offsets are
rebuilt in the original frame-row order, including interleaved archive layouts.
Point-supervision geometry fingerprints and their manifests are rebuilt after
checking the original evidence and physical-box preservation. Point decisions,
query text, instance IDs/order, supervision masks, images, and depth are retained.
Instruction query indices therefore continue to select the same objects.

## Training and checkpoint compatibility

`worldground3d_geometry.instance_to_legacy_model` is the single adapter for the
versioned data contract. Model tensors retain their historical WHL storage and
local-LHW rotation basis. The adapter changes dimensions and rotation together;
never feed a revision-3 rotation alongside old dimension ordering directly.

Old model weights keep the same parameter shapes. Omni3D's migrated targets
round-trip to the existing model targets. Other sources now enter that same
axis-role convention. Old package readers are supported by the adapter, but
release recipes pin the new package and partition-summary hashes; a mismatched
data root fails validation rather than silently training against stale metadata.

Dimensions and rotation are supervised directly against the fixed GT axes in
main, auxiliary and denoising losses. There is no equivalent-axis search or
symmetry option. Dimensions retain componentwise supervision, and rotation
uses the existing 6D-to-matrix chordal loss. A signed axis permutation is
penalized even when it describes the same unordered physical cuboid.

## Inference and evaluation

Serialized predictions include an explicit nested `box_lwh` object:

```python
box = prediction["box_lwh"]
dimensions = box["dimensions_lwh_m"]  # local X, Y, Z
rotation = box["rotation_cam"]        # paired LWH local-to-camera rotation
roll, pitch, yaw = box["rotation_rpy_rad"]
```

The existing top-level `dimensions`, `rotation_sincos`, and `rotation_6d`
retain the historical evaluator contract. Use the fields from one contract
together. The compact official AP exporter continues to consume the existing
fields. Official benchmark annotations, AP definitions and matching thresholds
are not rewritten. Raw orientation/scale diagnostic metrics retain their
existing representation-sensitive interpretation.

## Provenance

The one-off migration, validation and publication tools that produced the current
LWH package were retired after release; they remain in Git history.
