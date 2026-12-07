#!/usr/bin/env python3
"""RGB-only instruction inference on a local WorldGround3D-Bench checkout.

Each rank writes an atomic file per query for restartability. No target geometry
or target count is passed to the model. Metrics are computed separately.
"""
from __future__ import annotations
import argparse
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import pyarrow.parquet as pq
from PIL import Image
from tools.infer_worldground3d import prepare_inference_sample, _move_to_device
from vlmdet3d_vl.data.worldground3d_inputs import collate_worldground3d_samples
from vlmdet3d_vl.model.worldground3d.modeling import WorldGround3DForTraining
from vlmdet3d_vl.model.worldground3d.inference import load_worldground3d_for_inference, predict_worldground3d, serialize_worldground3d_predictions
from evalkit.benchmarks import MediaStore, query_shards
from evalkit.worldground3d_omni3d import _apply_intrinsics_mode


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def export_checkpoint(checkpoint):
    config_path = checkpoint / 'training_worldground3d_config.json'
    if config_path.exists():
        cfg = json.loads(config_path.read_text())
    else:
        # Only load a trusted training checkpoint; this file contains Python config objects.
        cfg = dict(torch.load(checkpoint / 'model_config.pt', map_location='cpu', weights_only=False)['worldground3d_config'])
    model = WorldGround3DForTraining.from_pretrained(worldground3d_config=cfg, torch_dtype=torch.bfloat16, device='cuda:0')
    state = torch.load(checkpoint / 'model_tp0_pp0.pt', map_location='cpu', weights_only=True)
    expected = set(model.state_dict())
    if expected != set(state):
        raise ValueError(f'Checkpoint mismatch: missing={sorted(expected-set(state))[:20]}, extra={sorted(set(state)-expected)[:20]}')
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or set(result.missing_keys) & expected:
        raise ValueError(str(result))
    model.save_pretrained(checkpoint)
    atomic_json(checkpoint / 'EXPORT_COMPLETE.json', {'checkpoint':str(checkpoint.resolve()), 'trainable_tensors':len(state), 'source_bytes':(checkpoint/'model_tp0_pp0.pt').stat().st_size})
    print('EXPORT_COMPLETE', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--export-only', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--intrinsics-mode', choices=('provided', 'predicted'), default='provided')
    args = ap.parse_args()
    torch.manual_seed(42)
    if args.export_only:
        export_checkpoint(args.checkpoint)
        return
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    rows = [row for path in query_shards(args.data_root, 'worldground3d_bench', 'text')
            for row in pq.read_table(path).to_pylist()]
    if args.limit:
        # Include negatives and multi-target queries in smoke validation.
        selected = [next(r for r in rows if len(r['bbox_3d']) == n) for n in (0, 1, 2)]
        rows = (selected + [r for r in rows if r not in selected])[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    records = args.out/'queries'
    records.mkdir(exist_ok=True)
    model = load_worldground3d_for_inference(args.checkpoint, device=device, torch_dtype=torch.bfloat16)
    start = time.monotonic()
    completed = 0
    with MediaStore(args.data_root) as media:
        for row in rows[rank::world]:
            dest = records/f'{row["id"]:05d}.json'
            if dest.exists():
                previous = json.loads(dest.read_text())
                assert previous['record_id'] == row['record_id']
                assert previous.get('intrinsics_mode', 'provided') == args.intrinsics_mode
                continue
            with Image.open(io.BytesIO(media.rgb(row['image_id']))) as im:
                image = im.convert('RGB')
            assert image.size == (row['width'], row['height'])
            sample = prepare_inference_sample(processor=model.qwen.processor, image=image,
                category=row['query'], referring_expression=row['query'],
                intrinsics=(torch.tensor(row['intrinsics_3x3'], dtype=torch.float32).reshape(3,3)
                            if args.intrinsics_mode == 'provided' else torch.eye(3)),
                min_pixels=1048576, max_pixels=1048576)
            batch = _move_to_device(collate_worldground3d_samples([sample]).to_dict(), device)
            _apply_intrinsics_mode(batch, args.intrinsics_mode)
            outputs = predict_worldground3d(model, batch=batch)
            prediction = serialize_worldground3d_predictions(outputs, row['query'], top_k=100)[0]
            # Geometry remains camera-frame metres; 2D fields aren't scored here.
            predictions = [{k:p[k] for k in ('score','center_cam','dimensions','rotation_sincos','rotation_6d') if k in p}
                           for p in prediction['geometry_predictions']]
            atomic_json(dest, {'id':row['id'], 'record_id':row['record_id'], 'query':row['query'],
                              'intrinsics_mode':args.intrinsics_mode, 'predictions':predictions})
            completed += 1
            if completed % 50 == 0 or completed == 1:
                print(json.dumps({'rank':rank, 'new_queries':completed, 'seconds':round(time.monotonic()-start,2)}), flush=True)
            del outputs, prediction, batch, sample
            image.close()
    atomic_json(args.out/f'rank_{rank}_done.json', {'rank':rank,'world_size':world,'new_queries':completed,'seconds':time.monotonic()-start,'intrinsics_mode':args.intrinsics_mode})


if __name__ == '__main__':
    main()
