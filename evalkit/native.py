"""WildDet3D text/monocular Bench and zero-shot AV2/ScanNet evaluation.

Metrics and annotation filtering call the unmodified, pinned official code.
Set PYTHONPATH to include the WildDet3D checkout and compiled vis4d ops.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import sys
import types
from pathlib import Path
import subprocess

from .benchmarks import fingerprint
from .catalog import EvalCatalog
from .omni3d import _atomic_json, _write_official_json

OFFICIAL_COMMIT = '1b8aa52b6ff3f00d0ebfa07175efc0c0c440964a'
CONFIGS = ('wilddet3d_bench', 'wilddet3d_argoverse2_ood', 'wilddet3d_scannet_ood')
AV2_BASE = ['regular vehicle', 'pedestrian', 'bicyclist', 'construction cone',
            'construction barrel', 'large vehicle', 'bus', 'truck', 'vehicular trailer', 'bicycle', 'motorcycle']
SCANNET_BASE = ['cabinet', 'bed', 'chair', 'sofa', 'table', 'door', 'window', 'picture',
                'counter', 'desk', 'curtain', 'refrigerator', 'toilet', 'sink', 'bathtub']
AV2_PROMPTS = {'regular vehicle': 'car', 'bicyclist': 'cyclist', 'construction cone': 'traffic cone',
               'construction barrel': 'barrier', 'large vehicle': 'van', 'vehicular trailer': 'trailer'}


def official_identity():
    # Upstream __init__ eagerly imports SAM3/LingBot model code. Metrics only
    # need this package namespace; load its unmodified evaluation submodules.
    root = Path(os.environ['WILDDET3D_ROOT']).resolve()
    if 'wilddet3d' not in sys.modules:
        package = types.ModuleType('wilddet3d')
        package.__path__ = [str(root/'wilddet3d')]
        sys.modules['wilddet3d'] = package
    import wilddet3d.eval.detect3d as module
    root = Path(module.__file__).resolve().parents[2]
    head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if head != OFFICIAL_COMMIT:
        raise RuntimeError(f'Official checkout must be {OFFICIAL_COMMIT}, found {head}')
    paths = ['wilddet3d/eval/detect3d.py', 'wilddet3d/data/datasets/coco3d.py',
             'wilddet3d/data/datasets/argoverse.py', 'wilddet3d/data/datasets/scannet.py',
             'wilddet3d/ops/box3d.py', 'wilddet3d/ops/iou_box3d.py', 'wilddet3d/ops/rotation.py', 'configs/base/callback.py',
             'configs/base/dataset/open.py', 'wilddet3d/connector.py']
    for name in paths:
        original = subprocess.check_output(['git', '-C', str(root), 'show', f'{head}:{name}'])
        if (root/name).read_bytes() != original:
            raise RuntimeError(f'Official source modified: {name}')
    import importlib.metadata
    import vis4d_cuda_ops
    return {'repository': 'https://github.com/allenai/WildDet3D', 'commit': head, 'unmodified_files': paths,
            'packages': {name: importlib.metadata.version(name) for name in
                         ('vis4d','pycocotools','torch','numpy','scipy','pyquaternion')},
            'vis4d_cuda_ops': str(Path(vis4d_cuda_ops.__file__).resolve())}



def settings(config, categories):
    if config == 'wilddet3d_bench':
        classes = {c['name']: c['id'] for c in categories}
        det = {name: i for i, name in enumerate(sorted(classes))}
        return det, classes, dict(iou_type='bbox', eval_prox=False,
                                  freq_rare_thresh=5, freq_freq_thresh=20)
    if config == 'wilddet3d_argoverse2_ood':
        from wilddet3d.data.datasets.argoverse import av2_class_map, av2_det_map
        return av2_det_map, av2_class_map, dict(iou_type='dist', eval_prox=True, base_classes=AV2_BASE)
    if config == 'wilddet3d_scannet_ood':
        from wilddet3d.data.datasets.scannet import scannet_class_map, scannet_det_map
        return scannet_det_map, scannet_class_map, dict(iou_type='dist', eval_prox=False, base_classes=SCANNET_BASE)
    raise ValueError(config)


def build_assets(hf_root, config, output):
    identity = official_identity()
    from wilddet3d.data.datasets.coco3d import COCO3D
    spec = EvalCatalog.load(hf_root).get(config)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    annotation = output/spec.metadata['annotation_filename']
    _write_official_json(spec, annotation, overwrite=True)
    det, classes, options = settings(config, spec.categories)
    # The Bench data loader disables the min-height filter, while its metric
    # evaluator retains COCO3D's default .0625. Preserve that official distinction.
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO3D(str(annotation), list(det), min_height_thres=0.0 if config == 'wilddet3d_bench' else .0625)
    from scipy.spatial.transform import Rotation
    queries = {}
    visual_boxes = {}
    for image_id in coco.imgs:
        names = set()
        image_boxes = {}
        for ann in coco.imgToAnns[image_id]:
            if ann['ignore'] or ann['category_name'] not in det:
                continue
            try:
                Rotation.from_matrix(ann['R_cam']).as_quat()
            except ValueError:
                continue
            names.add(ann['category_name'])
            x,y,w,h = ann['bbox']
            image_boxes.setdefault(ann['category_name'], []).append([x,y,x+w,y+h])
        if len(names) > 50:
            raise ValueError('Official random 50-prompt cap would be needed; refusing an implicit subsample')
        queries[str(image_id)] = sorted(names, key=det.get)
        visual_boxes[str(image_id)] = image_boxes
    summary = dict(config=config, split=spec.split, images=spec.rows, objects=spec.objects,
                   query_count=sum(map(len, queries.values())), annotation=str(annotation.resolve()),
                   annotation_fingerprint=fingerprint(annotation),
                   hf_manifest_fingerprint=fingerprint(EvalCatalog.load(hf_root).manifest_path),
                   official=identity, mode='text_monocular', metric_options=options,
                   prompt_aliases=AV2_PROMPTS if config == CONFIGS[1] else {}, queries=queries, visual_boxes=visual_boxes)
    _atomic_json(output/'protocol.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('queries','visual_boxes','official')}, indent=2), flush=True)
    return summary


def prediction_to_official(pred):
    import torch
    from scipy.spatial.transform import Rotation
    from vlmdet3d_vl.model.worldground3d.geometry.box_coder import sincos_01_to_rotation_matrix
    # Use the official conversion path (WHL -> WLH + WXYZ quaternion), rather
    # than assume corner order or rotation convention in a second converter.
    r = sincos_01_to_rotation_matrix(torch.tensor(pred['rotation_sincos'], dtype=torch.float32)).numpy()
    q = Rotation.from_matrix(r).as_quat()  # XYZW
    w,h,l = pred['dimensions']
    box3d = [*pred['center_cam'], w,l,h,q[3],q[0],q[1],q[2]]
    return torch.tensor(box3d, dtype=torch.float32)


def score(config, assets, predictions, out_dir, prompt_mode="category"):
    import torch
    official_identity()
    from wilddet3d.eval.detect3d import Detect3DEvaluator
    protocol = json.loads((Path(assets)/'protocol.json').read_text())
    if protocol['config'] != config or protocol['official'] != official_identity():
        raise ValueError('Protocol identity mismatch')
    annotation = Path(protocol['annotation'])
    if fingerprint(annotation) != protocol['annotation_fingerprint']:
        raise ValueError('Annotation changed after asset build')
    cats = json.loads(annotation.read_text())['categories']
    det, classes, options = settings(config, cats)
    evaluator = Detect3DEvaluator(det_map=det, cat_map=classes, annotation=str(annotation), **options)
    expected = {(key,name) for key,names in protocol['queries'].items() for name in names}
    seen = set()
    for line in Path(predictions).open():
        record = json.loads(line)
        key = (str(record['image_id']), record['category'])
        if record['sub_dataset'] != config or key not in expected or key in seen:
            raise ValueError(f'Unexpected/duplicate query: {key}')
        seen.add(key)
        preds = record['geometry_predictions']
        if not preds:
            continue
        boxes3d = torch.stack([prediction_to_official(p) for p in preds])
        evaluator.process_batch([int(key[0])],
            [torch.tensor([p['box2d_xyxy_pixel'] for p in preds], dtype=torch.float32)],
            [torch.tensor([p['score'] for p in preds], dtype=torch.float32)],
            [torch.full((len(preds),), det[key[1]], dtype=torch.int64)], [boxes3d])
    if seen != expected:
        raise ValueError(f'Incomplete predictions: {len(seen)} / {len(expected)} queries')
    output = Path(out_dir); output.mkdir(parents=True, exist_ok=True)
    metrics, report = evaluator.evaluate('3D')
    (output/'report.txt').write_text(report)
    extra = {}
    if config == 'wilddet3d_bench':
        metrics2d, report2d = evaluator.evaluate('2D')
        distance = Detect3DEvaluator(det_map=det, cat_map=classes, annotation=str(annotation),
                                    **dict(options, iou_type='dist'))
        distance._predictions = evaluator._predictions
        metrics_dist, report_dist = distance.evaluate('3D')
        (output/'report_2d.txt').write_text(report2d)
        (output/'report_distance.txt').write_text(report_dist)
        extra = {'metrics_2d': finite_metrics(metrics2d), 'metrics_distance': finite_metrics(metrics_dist)}
    document = dict(config=config, metrics=finite_metrics(metrics), queries=len(seen), **extra,
        mode={'category': 'text_monocular', 'box': 'box_monocular', 'point': 'point_monocular'}[prompt_mode], metric_units='official AP/ODS fractions in [0,1]',         official=protocol['official'], metric_options=options)
    _atomic_json(output/'metrics.json', document)
    from .canonical import write_report
    write_report(document, output/'canonical_summary.json')
    print(report, flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


def finite_metrics(values):
    return {k: float(v) if math.isfinite(float(v)) else None for k,v in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build','score'])
    parser.add_argument('--config', choices=CONFIGS, required=True)
    parser.add_argument('--assets', required=True)
    parser.add_argument('--data-root')
    parser.add_argument('--predictions')
    parser.add_argument('--out-dir')
    parser.add_argument('--prompt-mode', choices=('category','box','point'), default='category')
    args = parser.parse_args()
    if args.action == 'build':
        if not args.data_root: parser.error('--data-root is required for build')
        build_assets(args.data_root,args.config,args.assets)
    else:
        if not args.predictions or not args.out_dir: parser.error('score requires --predictions and --out-dir')
        score(args.config,args.assets,args.predictions,args.out_dir,args.prompt_mode)


if __name__ == '__main__':
    main()
