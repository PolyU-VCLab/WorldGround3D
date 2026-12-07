"""WorldGround3D-Bench scoring straight from the HF Parquet (exclusive query partitions + ZT@0.35).

GT, partition_category and domain all come from benchmarks/worldground3d_bench/text;
no external frozen assets. Boxes cross into the pinned WildDet scorer only through
evalkit.geometry. Mirrors evaluate.py in the HF dataset repository.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .benchmarks import query_shards, read_parquet
from .geometry import BOX_CONVENTION, PROTOCOL, prediction_box, scorer_box

ZT_THRESHOLD = 0.35
EXPECTED = dict(queries=17371, gt_objects=19047, zero_target=3788)
_GT = _PREDS = _OUT = None


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def bbox_2d_from_corners(corners, k):
    corners = np.asarray(corners)
    corners = corners[corners[:, 2] > 1e-6]
    if not len(corners):
        return [0., 0., 0., 0.]
    projected = corners @ np.asarray(k).reshape(3, 3).T
    projected = projected[:, :2] / projected[:, 2:3]
    lo, hi = projected.min(axis=0), projected.max(axis=0)
    return [*lo.tolist(), *(hi - lo).tolist()]


def prepare(data_root, prediction_dir, convention='legacy_whl_lhw'):
    prediction_dir = Path(prediction_dir)
    rows = [row for path in query_shards(data_root, 'worldground3d_bench', 'text') for row in read_parquet(path)]
    if len(rows) != EXPECTED['queries'] or len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f"Expected {EXPECTED['queries']} unique query IDs")
    expected_files = {f'{r["id"]:05d}.json' for r in rows}
    if {p.name for p in prediction_dir.glob('*.json')} != expected_files:
        raise ValueError('Expected exactly one prediction file per query (empty predictions must be explicit)')
    gt = {'images': [], 'annotations': [], 'categories': [{'id': 1, 'name': 'referred_object'}], 'info': {}}
    predictions, groups = [], defaultdict(list)
    zt = defaultdict(lambda: [0, 0])
    invalid_predictions = 0
    for row in rows:
        qid = row['id'] + 1
        for domain in ('overall', row['domain']):
            groups[f'{domain}/overall'].append(qid)
            if row['bbox_3d']:
                groups[f'{domain}/{row["partition_category"]}'].append(qid)
        gt['images'].append(dict(id=qid, width=row['width'], height=row['height']))
        for box, (x, y, x2, y2) in zip(row['bbox_3d'], row['bbox_2d']):
            gt['annotations'].append(dict(scorer_box(box), id=len(gt['annotations']) + 1, image_id=qid,
                category_id=1, category_name='referred_object', bbox=[x, y, x2 - x, y2 - y],
                area=(x2 - x) * (y2 - y), iscrowd=0, ignore=0, ignore2D=0, ignore3D=0))
        path = prediction_dir / f'{row["id"]:05d}.json'
        record = json.loads(path.read_bytes())
        if record.get('record_id') != row['record_id'] or record.get('query') != row['query']:
            raise ValueError(f'Prediction identity/query mismatch: {path.name}')
        if not isinstance(record.get('predictions'), list):
            raise ValueError('predictions must be an explicit list')
        valid_response = record.get('valid_response', True) and not record.get('parse_error', False)
        query_predictions = []
        for prediction in record['predictions']:
            try:
                score = float(prediction['score'])
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError('Invalid confidence')
                geom = scorer_box(prediction_box(prediction, convention))
                query_predictions.append(dict(geom, image_id=qid, category_id=1, score=score,
                                              bbox=bbox_2d_from_corners(geom['bbox3D'], row['intrinsics_3x3'])))
            except (ValueError, TypeError, KeyError):
                invalid_predictions += 1
                valid_response = False
        predictions += query_predictions
        if not row['bbox_3d']:
            # Invalid output earns 0 points and stays in the denominator.
            correct = valid_response and not any(p['score'] >= ZT_THRESHOLD for p in query_predictions)
            for domain in ('overall', row['domain']):
                zt[domain][0] += int(correct)
                zt[domain][1] += 1
    if len(gt['annotations']) != EXPECTED['gt_objects'] or zt['overall'][1] != EXPECTED['zero_target']:
        raise ValueError('Unexpected GT/zero-target census')
    zero_target = {domain: dict(correct=c, total=t, accuracy=c / t, threshold=ZT_THRESHOLD)
                   for domain, (c, t) in zt.items()}
    validation = dict(protocol=PROTOCOL, geometry_contract=BOX_CONVENTION, prediction_convention=convention,
                      queries=len(rows), gt_objects=len(gt['annotations']), predicted_boxes=len(predictions),
                      invalid_predictions=invalid_predictions, zero_target=zero_target)
    return gt, predictions, dict(groups), validation


def score(ground_truth, predictions, scratch):
    from pycocotools.coco import COCO
    from wilddet3d.eval.detect3d import Detect3DEvaluator
    # The official loader expects source-dataset metadata. Give it a compatible
    # view for initialization, then use the untouched query GT to avoid applying
    # Omni3D-specific small-object/visibility filters to a different benchmark.
    loader = copy.deepcopy(ground_truth)
    for ann in loader['annotations']:
        x, y, w, h = ann['bbox']
        ann.update(bbox2D_trunc=[x, y, x + w, y + h], bbox3D_cam=ann['bbox3D'], behind_camera=False,
                   valid3D=True, lidar_pts=-1, segmentation_pts=-1, depth_error=-1, truncation=-1, visibility=-1)
    scratch.mkdir(parents=True, exist_ok=True)
    loader_path = scratch / 'loader_ground_truth.json'
    loader_path.write_text(json.dumps(loader))
    evaluator = Detect3DEvaluator(det_map={'referred_object': 0}, cat_map={'referred_object': 1},
        annotation=str(loader_path), per_class_eval=False, eval_prox=False, iou_type='dist',
        freq_rare_thresh=0, freq_freq_thresh=0, enable_aprel3d=False)
    coco = COCO()
    coco.dataset = copy.deepcopy(ground_truth)
    coco.createIndex()
    evaluator._coco_gt = coco
    evaluator._predictions = copy.deepcopy(predictions)
    values, report = evaluator.evaluate('3D')
    return {k: (float(v) if math.isfinite(float(v)) else None) for k, v in values.items()}, report


def score_group(item):
    name, query_ids = item
    ids, dest = set(query_ids), _OUT / 'groups' / name
    dest.mkdir(parents=True, exist_ok=True)
    gt = {**_GT, 'images': [i for i in _GT['images'] if i['id'] in ids],
          'annotations': [a for a in _GT['annotations'] if a['image_id'] in ids]}
    predictions = [p for p in _PREDS if p['image_id'] in ids]
    with (dest / 'scorer.log').open('w') as log, contextlib.redirect_stdout(log):
        metrics, report = score(gt, predictions, dest / 'cache')
    result = {'queries': len(ids), 'gt_objects': len(gt['annotations']),
              'predicted_boxes': len(predictions), 'metrics': metrics}
    write_json(dest / 'metrics.json', result)
    (dest / 'official_metric_report.txt').write_text(report)
    return name, result


def main():
    global _GT, _PREDS, _OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True, help='Directory containing per-query JSON files')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prediction-convention', choices=('legacy_whl_lhw', BOX_CONVENTION),
                        default='legacy_whl_lhw')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--checkpoint-step', type=int)
    parser.add_argument('--validate-only', action='store_true', help='Check data/prediction identities without scoring')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Use a new empty output directory')
    _OUT = args.out
    _OUT.mkdir(parents=True, exist_ok=True)
    _GT, _PREDS, groups, validation = prepare(args.data_root, args.predictions, args.prediction_convention)
    write_json(_OUT / 'input_validation.json', validation)
    if args.validate_only:
        print('Input validation passed; metrics were not computed', flush=True)
        return
    from .native import official_identity
    official = official_identity()
    if args.workers == 1:
        results = dict(map(score_group, groups.items()))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
            results = dict(pool.map(score_group, groups.items()))
    document = dict(benchmark='WorldGround3D Bench', checkpoint_step=args.checkpoint_step, official=official,
                    **validation, groups=results)
    write_json(_OUT / 'metrics.json', document)
    from .canonical import write_report
    write_report(document, _OUT / 'canonical_summary.json')
    write_json(_OUT / 'zero_target_summary.json', validation['zero_target'])
    (_OUT / 'DONE').touch()
    print(json.dumps(results['overall/overall']['metrics']), flush=True)


if __name__ == '__main__':
    main()
