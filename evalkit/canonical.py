"""Canonical box geometry and explicit reporting of pinned canonical metrics.

Raw scorer outputs remain authoritative and are never renamed or overwritten.
This module does not select a transform using ground truth or change matching.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

POLICY = 'wilddet3d-canonical-y'
SCORER_COMMIT = '1b8aa52b6ff3f00d0ebfa07175efc0c0c440964a'


def canonicalize_box_whl(dimensions, rotation):
    """Return paired WHL dimensions and local-LHW rotation in canonical form.

    Swap W/L with a local Y rotation when W>L; fold yaw to [0, pi).
    This is a fixed, GT-independent representation change that preserves the
    unordered corners. It does not resolve all 24 cuboid symmetries.
    The legacy model contract uses dimensions [W,H,L] and local axes [L,H,W].
    Do not apply this directly to an XYZ=LWH rotation.
    """
    d = [float(x) for x in dimensions]
    r = [[float(x) for x in row] for row in rotation]
    if len(d) != 3 or any(not math.isfinite(x) or x <= 0 for x in d):
        raise ValueError('Expected three finite positive WHL dimensions')
    if len(r) != 3 or any(len(row) != 3 for row in r):
        raise ValueError('Expected a 3x3 rotation')
    if any(not math.isfinite(x) for row in r for x in row):
        raise ValueError('Nonfinite rotation')
    determinant = (r[0][0]*(r[1][1]*r[2][2]-r[1][2]*r[2][1])
                   -r[0][1]*(r[1][0]*r[2][2]-r[1][2]*r[2][0])
                   +r[0][2]*(r[1][0]*r[2][1]-r[1][1]*r[2][0]))
    residual = max(abs(sum(r[k][i]*r[k][j] for k in range(3)) - int(i == j))
                   for i in range(3) for j in range(3))
    if abs(determinant-1) > 1e-3 or residual > 1e-3:
        raise ValueError('Expected a proper orthonormal rotation; do not silently repair GT')
    if d[0] > d[2]:
        d[0], d[2] = d[2], d[0]
        r = [[-row[2], row[1], row[0]] for row in r]
    yaw = math.atan2(-r[2][0], r[0][0])
    if yaw < 0 or yaw > math.pi-1e-4:
        r = [[-row[0], row[1], -row[2]] for row in r]
    return d, r


def preferred_metrics(metrics):
    """Select explicitly named canonical fields; never fall back to raw AOE."""
    if 'AOE_Canonical' not in metrics:
        raise ValueError('Missing AOE_Canonical: score with the pinned evaluator first')
    if 'ODS' in metrics and 'ODS_Canonical' not in metrics:
        raise ValueError('Missing ODS_Canonical')
    return {key: metrics[key] for key in ('AP', 'ATE', 'ASE', 'AOE_Canonical', 'ODS_Canonical')
            if key in metrics}


def canonical_report(document):
    """Build a sidecar report from already scored results, with raw provenance."""
    if 'groups' in document:
        views = {name: group['metrics'] for name, group in document['groups'].items()}
        source_view = 'groups.<domain>/<family>.metrics'
    elif document.get('config') == 'wilddet3d_bench':
        # The root `metrics` entry is the optional 3D-IoU result, not Bench AP.
        views = {'overall': document['metrics_distance']}
        source_view = 'metrics_distance'
    elif 'overall' in document and '3D' in document['overall']:
        views = {'overall': document['overall']['3D']['metrics']}
        views.update({name: row['3D']['metrics'] for name, row in document.get('per_subset', {}).items()})
        source_view = 'overall.3D.metrics / per_subset.<source>.3D.metrics'
    elif 'metrics' in document:
        views = {'overall': document['metrics']}
        source_view = 'metrics'
    else:
        raise ValueError('Unrecognized metric document')
    return {'schema': 'canonical_metric_report', 'orientation_policy': POLICY,
            'scorer_commit': SCORER_COMMIT, 'source_view': source_view,
            'units': {'AP_ODS': 'fraction', 'errors': 'dimensionless'},
            'operation': 'select_existing_official_canonical_metrics',
            'groups': {name: {'primary': preferred_metrics(m),
                              'raw_orientation_reference': {k: m[k] for k in ('AOE','AOE_Sym','ODS','ODS_Sym') if k in m}}
                       for name, m in views.items()}}


def write_report(document, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    temporary.write_text(json.dumps(canonical_report(document), indent=2, allow_nan=False)+'\n')
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.metrics.resolve() == args.out.resolve():
        parser.error('Use a separate output path; preserve the raw metrics')
    if args.out.exists():
        parser.error('Output already exists')
    result = canonical_report(json.loads(args.metrics.read_bytes()))
    result['source_metrics'] = str(args.metrics.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
