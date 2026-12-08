from __future__ import annotations

import bisect
from collections import OrderedDict
import hashlib
import io
import json
import importlib
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .worldground3d_inputs import WorldGround3DSample, prepare_qwen35_processor_inputs, validate_qwen35_image_grid_matches_raster
from .worldground3d_dataset_utils import _load_official_processor, _parse_batch_index
from worldground3d.data.prompts import format_category_prompt, format_visual_prompts, normalize_visual_prompt
from .groundverse_filter import balanced_omni3d_3d_is_ignored
from .omni3d_category_boxes import CategoryBoxOverlay
from .frozen_records import AnnotationStore
from .multiformat_recipe import (read_recipe, recipe_size, partition_size, package_root,
                                 subsample_indices, OMNI3D_SOURCES)
from .rgb_intrinsics_resize import WORLDGROUND3D_MIN_PIXELS, WORLDGROUND3D_MAX_PIXELS, worldground3d_resize_crop_pad_transform
from vlmdet3d_vl.worldground3d_geometry import instance_to_legacy_model
from ..model.worldground3d.geometry.box_coder import rotation_matrix_to_sincos_01


def visual_candidate_probabilities(candidates):
    """Optional training-only joint weights, after visibility/eligibility filtering."""
    if not any('_posttrain_joint_weight' in q for q in candidates):
        return None
    weights = np.asarray([q.get('_posttrain_joint_weight', 1.0) for q in candidates], dtype=np.float64)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Visual prompt joint weights must be finite and positive')
    return weights / weights.sum()


def select_visual_candidate_positions(candidates, count, rng):
    """Keep an optional eligible anchor, then draw distinct remaining prompts."""
    anchors = [i for i, q in enumerate(candidates) if q.get('_posttrain_required_anchor', False)]
    if len(anchors) > 1:
        raise ValueError('At most one priority anchor is allowed per record')
    if not anchors:
        return rng.choice(len(candidates), count, replace=False, p=visual_candidate_probabilities(candidates))
    anchor = anchors[0]
    if count == 1:
        return np.asarray([anchor], dtype=np.int64)
    rest = [i for i in range(len(candidates)) if i != anchor]
    probabilities = visual_candidate_probabilities([candidates[i] for i in rest])
    chosen = rng.choice(len(rest), count - 1, replace=False, p=probabilities)
    result = np.asarray([anchor] + [rest[int(i)] for i in chosen], dtype=np.int64)
    rng.shuffle(result)
    return result


def _affine(size, augmentation, min_pixels, max_pixels):
    if augmentation.policy != 'wilddet3d_square':
        raise ValueError('Only 1024 square preprocessing is supported')
    t = worldground3d_resize_crop_pad_transform(source_size_wh=size, resize_scale=augmentation.resize_scale)
    matrix = np.array([[t.scale_x, 0, t.translate_x], [0, t.scale_y, t.translate_y], [0, 0, 1]], dtype=np.float64)
    return t.output_size_wh, matrix


def _box(instance, matrix, size):
    original = next((instance.get(key) for key in ('bbox2d_tight_xyxy','bbox2d_trunc_xyxy','bbox2d_proj_xyxy') if instance.get(key) is not None), None)
    if original is None:
        return None
    box = np.asarray(original, dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all():
        return None
    box = box * [matrix[0,0], matrix[1,1], matrix[0,0], matrix[1,1]] + [matrix[0,2], matrix[1,2], matrix[0,2], matrix[1,2]]
    box = np.clip(box, 0, [*size, *size])
    # Check the representation consumed by targets/prompts: a narrow clipped
    # float64 box can collapse to zero width/height when converted to float32.
    box = box.astype(np.float32)
    return box if np.all(box[2:] > box[:2]) else None


def _permuted(index, count, seed):
    if count <= 1:
        return 0
    rng = np.random.default_rng(seed)
    factor = int(rng.integers(1, count))
    while math.gcd(factor, count) != 1:
        factor = (factor + 1) % count or 1
    return (factor * index + int(rng.integers(count))) % count


class MultiformatWorldGround3DDataset(Dataset):
    uses_epoch_indices = True

    def __init__(self, meta_path, qwen_model_id, data_root=None, processor=None,
                 qwen_revision=None, max_length=16384, min_pixels=WORLDGROUND3D_MIN_PIXELS,
                 max_pixels=WORLDGROUND3D_MAX_PIXELS, augmentation_policy='wilddet3d_square',
                 max_samples=None, query_surface_xyz=False,
                 depth_completion_overlay=None, depth_completion_receipt_sha256=None):
        self.meta = meta_path if isinstance(meta_path, dict) else read_recipe(meta_path)
        self.recipe_identity = self.meta['_sha256']
        self.min_pixels, self.max_pixels = int(min_pixels), int(max_pixels)
        self.max_length = int(max_length)
        self.augmentation_policy = augmentation_policy
        self.query_surface_xyz = bool(query_surface_xyz)
        if self.query_surface_xyz and not self.meta.get('depth_supervision',{}).get('enabled',True):
            raise ValueError('XYZ requires depth label supervision')
        self.depth_overlay = Path(depth_completion_overlay).resolve() if depth_completion_overlay else None
        self.overlay_readers = {}; self.overlay_receipt = None
        if self.depth_overlay is not None:
            receipt=self.depth_overlay/'DEPTH_COMPLETION_RELEASE.json'
            if hashlib.sha256(receipt.read_bytes()).hexdigest()!=depth_completion_receipt_sha256:
                raise ValueError('Completion receipt identity mismatch')
            self.overlay_receipt=json.loads(receipt.read_text())
            if self.overlay_receipt['status']!='COMPLETION_OVERLAY_READY_WITH_EXPLICIT_SKIPS':
                raise ValueError('Incomplete completion release')

        self.processor = processor or _load_official_processor(qwen_model_id, revision=qwen_revision,
            min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        self.seed = int(self.meta.get('seed', 42))
        self._length = recipe_size(self.meta)
        if max_samples is not None:
            self._length = min(self._length, int(max_samples))
        if self._length <= 0:
            raise ValueError('max_samples must be positive')
        self.children = []
        if '_children' in self.meta:
            for child, weight in self.meta['_children']:
                dataset = MultiformatWorldGround3DDataset(child, qwen_model_id, data_root=data_root,
                    processor=self.processor, max_length=max_length, min_pixels=min_pixels, max_pixels=max_pixels,
                    augmentation_policy=augmentation_policy, query_surface_xyz=query_surface_xyz,
                    depth_completion_overlay=depth_completion_overlay, depth_completion_receipt_sha256=depth_completion_receipt_sha256)
                self.children.append((dataset, weight))
            self.task_probabilities = np.array([weight for _, weight in self.children], dtype=float)
            self.task_probabilities /= self.task_probabilities.sum()
            self.child_repeats = [item.get('repeat', 1) for item in self.meta['tasks']]
            self.child_ends = np.cumsum([len(child)*repeat for (child, _), repeat
                                        in zip(self.children, self.child_repeats)]).tolist()
            self.recipe_identity = hashlib.sha256((self.recipe_identity + ''.join(
                child.recipe_identity for child, _ in self.children)).encode()).hexdigest()
            return
        self.root = package_root(self.meta, data_root)
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        decoder = importlib.import_module('unified_grounding.decoder')
        if not Path(decoder.__file__).resolve().is_relative_to(self.root):
            raise ValueError('unified_grounding decoder was loaded from a different package root')
        self.reader_class = decoder.GroundingDataset
        self.point_decision = importlib.import_module('unified_grounding.point_supervision').decision_for_query
        self.task = self.meta['task']
        self.entries = self.meta['datasets']
        self.category_box_overlay = None
        if self.task == 'category' and self.meta.get('omni3d_2d_policy', 'package') == 'overlay':
            entries = [entry for entry in self.entries if entry['source'] in OMNI3D_SOURCES]
            if entries:
                root = os.environ.get('GROUNDING_ANNOTATION_OVERLAY_ROOT')
                if not root:
                    raise ValueError('set GROUNDING_ANNOTATION_OVERLAY_ROOT to the portable annotation overlay')
                self.category_box_overlay = CategoryBoxOverlay(root, self.root, entries)
                self.recipe_identity = hashlib.sha256((self.recipe_identity +
                    self.category_box_overlay.identity).encode()).hexdigest()
        self.sizes = [partition_size(self.meta, entry) for entry in self.entries]
        self.ends = np.cumsum(self.sizes).tolist()
        self.readers, self.selectors = {}, {}
        self.frame_selectors = {}
        self.category_pools = {}
        for entry in self.entries:
            self.category_pools.setdefault(entry['source'], set()).update(entry.get('category_pool', []))
            directory = (self.root / entry['partition']).resolve()
            if not directory.is_relative_to(self.root):
                raise ValueError('partition escapes package root')
        self.category_pools = {key: sorted(value) for key, value in self.category_pools.items()}

    def __len__(self):
        return self._length

    def _reader(self, partition):
        if partition not in self.readers:
            entry = self.entries[partition]
            directory = self.root / entry['partition']
            view = entry['view']
            reader = self.reader_class(directory, query_file=view['query_file'])
            selector = np.load(directory / view['selector'], mmap_mode='r', allow_pickle=False)
            if selector.ndim != 1 or selector.dtype != np.int64 or len(selector) != view['selected_query_rows']:
                raise ValueError('invalid query selector/count')
            if len(reader) != view['query_rows'] or (len(selector) and (selector[0] < 0 or selector[-1] >= len(reader))):
                raise ValueError('query offsets/count mismatch')
            if self.task == 'visual_prompt':
                frames = subsample_indices(self.meta, entry, int(entry['frames']), 'frames')
                if frames is not None:
                    self.frame_selectors[partition] = frames
            else:
                positions = subsample_indices(self.meta, entry, len(selector), 'queries')
                if positions is not None:
                    selector = np.asarray(selector)[positions]
            self.readers[partition], self.selectors[partition] = reader, selector
        return self.readers[partition], self.selectors[partition]

    def _sample(self, reader, index, **kwargs):
        record = reader.sample(index, **kwargs)
        if (self.depth_overlay is None or not kwargs.get('decode_depth_dense')
                or record.get('depth_dense_m') is not None):
            return record
        ann = record['annotation']
        part = ann['source'] + '/' + ann['split']
        if part not in self.overlay_receipt['partitions']:
            return record
        if part not in self.overlay_readers:
            from unified_grounding.dense_depth import DenseDepthIndex
            directory = self.depth_overlay / part
            expected = self.overlay_receipt['partitions'][part]['index_sha256']
            if hashlib.sha256((directory/'depth_dense_index.jsonl').read_bytes()).hexdigest() != expected:
                raise ValueError('Completion index changed since publication')
            # Overlay supplies depth payloads, not task-specific query views.
            # Its published grounding index is available even for visual callers.
            ds = self.reader_class(directory, query_file='grounding.jsonl')
            dense = DenseDepthIndex(directory, len(reader._offsets['media_index.jsonl']))
            self.overlay_readers[part] = ds, dense
        ds, dense = self.overlay_readers[part]
        row = dense.row(record['query']['media_row'], record['media'], ann)
        spec = row['depth_dense'] if row else None
        if spec is not None:
            if not spec['uri'].startswith('tar+range://depth_completion_gaps/'):
                raise ValueError('Expected additive completion; existing labels must come from source reader')
            from unified_grounding.dense_depth import decode_depth_dense
            record['depth_dense_m'], record['depth_dense_valid_mask'] = decode_depth_dense(ds.payload(spec), spec)
            record['depth_dense_spec'] = spec
        return record


    def _frame_queries(self, reader, selector, frame):
        # Published visual rows are media-row ordered. Binary search avoids
        # materializing or rescanning tens of millions of JSONL records.
        low, high = 0, len(selector)
        while low < high:
            middle = (low + high)//2
            query = reader.row(reader.query_file, int(selector[middle]))
            if query['media_row'] < frame:
                low = middle + 1
            else:
                high = middle
        queries = []
        position = low
        while position < len(selector):
            query = reader.row(reader.query_file, int(selector[position]))
            if query['media_row'] != frame:
                break
            queries.append(query)
            position += 1
        return (int(selector[low]) if queries else None), queries

    def __getitem__(self, index):
        epoch = 0
        if isinstance(index, dict):
            epoch, index = int(index['epoch']), index['index']
        row, augmentation, keep_intrinsics = _parse_batch_index(index, augmentation_policy=self.augmentation_policy)
        if not 0 <= row < len(self):
            raise IndexError(row)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, row, augmentation.seed]))
        if self.children:
            if self.meta.get('sampling_mode') == 'budgeted':
                row %= self.child_ends[-1]  # deterministic padding to the global batch multiple
                choice = bisect.bisect_right(self.child_ends, row)
                local = row - (self.child_ends[choice-1] if choice else 0)
                child = self.children[choice][0]
                child_pass, child_row = divmod(local, len(child))
                child_index = (child_row, *index[1:]) if isinstance(index, (tuple, list)) else child_row
                return child[dict(index=child_index, epoch=epoch*self.child_repeats[choice]+child_pass)]
            choice = int(rng.choice(len(self.children), p=self.task_probabilities))
            child = self.children[choice][0]
            child_row = int(rng.integers(len(child)))
            child_index = (child_row, *index[1:]) if isinstance(index, (tuple, list)) else child_row
            return child[dict(index=child_index, epoch=epoch)]
        partition = bisect.bisect_right(self.ends, row)
        local = row - (self.ends[partition-1] if partition else 0)
        entry = self.entries[partition]
        reader, selector = self._reader(partition)
        depth_labels = self.query_surface_xyz
        negative = False
        if self.task == 'visual_prompt':
            frame_ids = self.frame_selectors.get(partition)
            frame = int(frame_ids[local]) if frame_ids is not None else local
            record = None
            for attempt in range(64):
                anchor, queries = self._frame_queries(reader, selector, frame)
                if anchor is not None:
                    record = self._sample(reader,anchor, decode_rgb=True, decode_depth=depth_labels, decode_depth_dense=depth_labels)
                    sample = self._make_sample(record, queries, rng, augmentation, keep_intrinsics, reader)
                    if sample is not None:
                        sample.targets['frame_resample_count'] = attempt
                        return sample
                position = int(rng.integers(len(frame_ids) if frame_ids is not None else entry['frames']))
                frame = int(frame_ids[position]) if frame_ids is not None else position
            raise ValueError(f'No visible eligible visual targets after 64 frame draws: {entry["partition"]}')
        positives = math.floor(len(selector) * float(entry.get('keep_probability', 1)))
        if positives == 0:
            raise ValueError('partition has no retained positives')
        negative_requested = self.task == 'category' and local >= positives
        query_position = _permuted(local % positives, len(selector), np.random.SeedSequence([self.seed, epoch, partition]))
        record = self._sample(reader,int(selector[query_position]), decode_rgb=True, decode_depth=depth_labels, decode_depth_dense=depth_labels)
        if negative_requested:
            present = {instance.get('category_name') for instance in record['annotation']['instances']}
            absent = [name for name in self.category_pools[entry['source']] if name not in present]
            if absent:
                record['query'] = dict(record['query'], category_name=str(rng.choice(absent)))
                record['instance_indices'] = np.empty(0, dtype=np.int64)
                record['target_supervision'] = []
                negative = True
        sample = self._make_sample(record, None, rng, augmentation, keep_intrinsics, reader)
        sample.targets.update(is_negative=negative, negative_requested=negative_requested,
                              negative_pool_empty=negative_requested and not negative)
        return sample

    def _make_sample(self, record, visual_queries, rng, augmentation, keep_intrinsics, reader):
        annotation, query = record['annotation'], record['query']
        original_size = tuple(annotation['image_size_wh'])
        if tuple(record['rgb'].shape[:2][::-1]) != original_size:
            raise ValueError('decoded RGB and annotation size mismatch')
        size, matrix = _affine(original_size, augmentation, self.min_pixels, self.max_pixels)
        from .rgb_intrinsics_resize import worldground3d_resize_crop_pad_rgb_and_intrinsics
        rgb, _, _ = worldground3d_resize_crop_pad_rgb_and_intrinsics(
            Image.fromarray(record['rgb']), torch.eye(3),
            resize_scale=augmentation.resize_scale,
        )
        camera_valid = annotation['camera_intrinsics'] is not None
        original_K = np.asarray(annotation['camera_intrinsics'], dtype=np.float64) if camera_valid else np.eye(3)
        # The trainer casts top-level FP32 inputs to BF16. Retain calibration
        # precision here; the model explicitly converts it to FP32 geometry.
        camera = torch.tensor(matrix @ original_K, dtype=torch.float64)
        instances = annotation['instances']
        all_boxes = [_box(instance, matrix, size) for instance in instances]
        # Freeze the existing 3D quality gate while changing only 2D targets.
        quality_boxes = all_boxes
        quarantined = set()
        if (self.task == 'category' and annotation['source'] in OMNI3D_SOURCES
                and self.meta.get('omni3d_2d_policy', 'package') == 'overlay'):
            overlay_targets = self.category_box_overlay.targets(annotation)
            quarantined = {i for i, item in enumerate(overlay_targets) if not item['association_valid']}
            all_boxes = [quality_boxes[i] if i in quarantined else
                         _box({'bbox2d_tight_xyxy': item['bbox2d_target_xyxy']}, matrix, size)
                         for i, item in enumerate(overlay_targets)]
        prompts, anchors = [], []
        selected, supervision = [], []
        if self.task == 'visual_prompt':
            candidates = []
            assessed = reader._point_supervision_index.row(query['media_row'], record['media'], annotation)
            for candidate in visual_queries:
                ids = candidate['instance_indices']
                if len(ids) != 1:
                    raise ValueError('visual query must select exactly one instance')
                idx = ids[0]
                instance = instances[idx]
                allowed = self.meta.get('category_whitelist')
                if allowed is not None and instance['category_name'] not in allowed:
                    continue
                if (idx not in candidate['instance_indices_3d'] or instance['ignore'] or not instance['use_for_objectness']
                        or not instance['supervision']['bbox_3d'] or all_boxes[idx] is None
                        or instance['center_cam_m'][2] <= 0):
                    continue
                candidates.append(candidate)
            if not candidates:
                return None
            limits = self.meta['sampling']['prompts_per_image']
            maximum = min(int(limits['max']), len(candidates))
            count = int(rng.integers(min(int(limits['min']), maximum), maximum + 1))
            for position in select_visual_candidate_positions(candidates, count, rng):
                candidate = candidates[int(position)]
                idx = candidate['instance_indices'][0]
                decision = self.point_decision(assessed, candidate)
                point = candidate['prompt'].get('point_xy')
                kind, coords = 'bbox', all_boxes[idx]
                if decision['eligible'] and point is not None and rng.random() < float(self.meta['sampling'].get('point_probability', .5)):
                    transformed = (matrix @ np.array([*point, 1.]))[:2]
                    if np.all(transformed >= 0) and np.all(transformed < size):
                        kind, coords = 'point', transformed
                prompt, anchor = normalize_visual_prompt(kind, coords, size)
                prompts.append(prompt)
                anchors.append(anchor)
                selected.append(idx)
                supervision.append(dict(classification=True, bbox_2d=True, bbox_3d=True,
                                         confidence_3d=bool(instances[idx]['supervision']['confidence_3d'])))
            text = format_visual_prompts(prompts)
        else:
            for idx, flags in zip(record['instance_indices'], record['target_supervision']):
                if int(idx) not in quarantined and all_boxes[int(idx)] is not None:
                    selected.append(int(idx))
                    supervision.append(flags)
            text = format_category_prompt(query['category_name']) if self.task == 'category' else query['prompt']['text']
            if not isinstance(text, str) or not text.strip():
                raise ValueError('referring requires a non-empty supplied expression')
        label_text = query['category_name'] if self.task == 'category' else text
        centers, dims, rotations, valid3d = [], [], [], []
        nonpositive_center_count = 0
        for idx, flags in zip(selected, supervision):
            instance = instances[idx]
            active = bool(flags['bbox_3d'])
            if active and instance['center_cam_m'][2] <= 0:
                # A cuboid can intersect the visible frustum while its center
                # lies behind the camera. The positive-depth coder cannot
                # represent it; preserve its valid 2D/classification targets.
                active = False
                nonpositive_center_count += 1
            if (active and annotation['source'] in OMNI3D_SOURCES
                    and self.meta.get('omni3d_quality_policy', 'package') == 'balanced'):
                active = not balanced_omni3d_3d_is_ignored(instance,
                    transformed_box_xyxy=quality_boxes[idx], image_size_wh=original_size)
            valid3d.append(active)
            if active:
                if not camera_valid:
                    raise ValueError('3D target has no camera intrinsics')
                center = np.asarray(instance['center_cam_m'], dtype=np.float32)
                dimensions = np.asarray(instance['dimensions_xyz_m'], dtype=np.float32)
                rotation = np.asarray(instance['rotation_cam'], dtype=np.float32)
                if (not np.isfinite(center).all() or center[2] <= 0 or not np.isfinite(dimensions).all()
                        or (dimensions <= 0).any() or rotation.shape != (3,3)
                        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-4) or np.linalg.det(rotation) < 0):
                    raise ValueError('invalid active 3D target geometry')
                centers.append(center)
                # Decode the versioned data contract into the checkpoint-compatible
                # WHL/local-LHW model interface, transforming dimensions AND axes.
                model_dimensions, model_rotation = instance_to_legacy_model(instance)
                dims.append(model_dimensions)
                rotations.append(rotation_matrix_to_sincos_01(torch.from_numpy(model_rotation)).numpy())
            else:
                centers.append([0,0,1]); dims.append([1,1,1]); rotations.append([.5,1,.5,1,.5,1])
        selected_set = set(selected)
        ignore = [box for idx, (instance, box) in enumerate(zip(instances, all_boxes))
                  if box is not None and idx not in selected_set and (idx in quarantined or self.task != 'category' or self.meta.get('category_other_class_policy', 'background') == 'ignore' or instance.get('ignore')
                  or instance.get('semantic_ignore') or instance.get('ignore_as_negative')
                  or instance.get('category_name') == query['category_name'])]
        target = dict(valid=True, valid_3d=any(valid3d), camera_intrinsics=camera.clone(),
            camera_intrinsics_valid=camera_valid, image_size=torch.tensor(size, dtype=torch.float32),
            gt_boxes2d_xyxy=torch.tensor(np.array([all_boxes[i] for i in selected], dtype=np.float32).reshape(-1,4)),
            gt_center_cam=torch.tensor(np.array(centers, dtype=np.float32).reshape(-1,3)),
            gt_dims_whl=torch.tensor(np.array(dims, dtype=np.float32).reshape(-1,3)),
            gt_euler_sincos_01=torch.tensor(np.array(rotations, dtype=np.float32).reshape(-1,6)),
            gt_3d_valid_mask=torch.tensor(valid3d, dtype=torch.bool),
            gt_2d_valid_mask=torch.tensor([bool(x['bbox_2d']) for x in supervision], dtype=torch.bool),
            gt_classification_valid_mask=torch.tensor([bool(x['classification']) for x in supervision], dtype=torch.bool),
            gt_confidence_3d_valid_mask=torch.tensor([bool(x['confidence_3d']) and valid for x, valid in zip(supervision, valid3d)], dtype=torch.bool),
            gt_categories=[instances[i]['category_name'] for i in selected],
            gt_instance_ids=[instances[i]['instance_id'] for i in selected], gt_instance_indices=selected,
            ignore_boxes2d_xyxy=torch.tensor(np.array(ignore, dtype=np.float32).reshape(-1,4)),
            matching_mode='prompt_order' if self.task == 'visual_prompt' else 'hungarian',
            task=self.task, source=annotation['source'], media_id=annotation['media_id'], visual_prompts=prompts)
        target['nonpositive_center_depth_count'] = nonpositive_center_count
        content = [dict(type='image', image=rgb)]
        content.append(dict(type='text', text=text))
        inputs = prepare_qwen35_processor_inputs(self.processor, [dict(role='user', content=content)],
            image_count=len(content)-1, padding=False, truncation=False, do_resize=False)
        if inputs['input_ids'].shape[-1] > self.max_length:
            raise ValueError('multimodal prompt exceeds max_length; increase SEQ_LEN instead of truncating prompts/images')
        inputs['visual_prompt_points'] = torch.tensor(np.array(anchors, dtype=np.float32).reshape(-1,2))
        tx, ty = matrix[0,2], matrix[1,2]
        inputs['image_valid_bounds'] = torch.tensor([
            max(0.,tx), max(0.,ty),
            min(size[0],tx+matrix[0,0]*original_size[0]),
            min(size[1],ty+matrix[1,1]*original_size[1])], dtype=torch.float64)
        validate_qwen35_image_grid_matches_raster(inputs, size)
        target['ldcm_available'] = False
        if self.query_surface_xyz:
            from .query_surface_xyz_points import sample_query_surface_xyz_points
            point_rng=np.random.default_rng(int(rng.integers(0,2**63)))
            target['surface_xyz_points']=sample_query_surface_xyz_points(record,selected,valid3d,
                [all_boxes[i] for i in selected],original_K=original_K,original_to_current=matrix,
                image_size_wh=size,rng=point_rng,points=16)
            target['depth_supervision_available']=bool(target['surface_xyz_points']['valid'].any())
            target['ldcm_available']=record.get('depth_dense_m') is not None
            target['original_depth_available']=record.get('depth_m') is not None
        return WorldGround3DSample(qwen_inputs=inputs, category_text=label_text, K=camera,
            image_size=torch.tensor(size), targets=target, geometry_loss_valid=True,
            input_camera_intrinsics_mask=bool(keep_intrinsics and camera_valid))


class FrozenRecordDataset(MultiformatWorldGround3DDataset):
    """Pre-sampled training records read from one frozen-record file."""

    def __init__(self,meta_path,qwen_model_id,data_root=None,processor=None,qwen_revision=None,max_length=16384,min_pixels=WORLDGROUND3D_MIN_PIXELS,max_pixels=WORLDGROUND3D_MAX_PIXELS,augmentation_policy='wilddet3d_square',max_samples=None,query_surface_xyz=True,cache_decoded_record=False,**kwargs):
        recipe = meta_path if isinstance(meta_path, dict) else read_recipe(meta_path)
        self.root = package_root(recipe, data_root)
        self.store = AnnotationStore.from_recipe(recipe, self.root)
        self.recipe_identity = self.store.receipt['annotation_sha256']
        self.document_meta = dict(self.store.metadata, _path=str(self.store.path),
                                  _sha256=self.recipe_identity, _frozen=True)
        self.seed = int(self.document_meta['seed'])
        self._length = len(self.store)
        if max_samples is not None:self._length=min(self._length,int(max_samples))
        self.processor=processor or _load_official_processor(qwen_model_id,revision=qwen_revision,min_pixels=min_pixels,max_pixels=max_pixels)
        self.min_pixels,self.max_pixels=int(min_pixels),int(max_pixels);self.max_length=int(max_length);self.augmentation_policy=augmentation_policy
        self.cache_decoded_record=bool(cache_decoded_record);self._decoded_record=None
        self.query_surface_xyz=query_surface_xyz;self.category_box_overlay=None;self.readers=OrderedDict();self._reader_pid=None
        sys.path.insert(0,str(self.root))
        from unified_grounding.decoder import GroundingDataset
        from unified_grounding.point_supervision import decision_for_query
        self.reader_class=GroundingDataset;self.point_decision=decision_for_query
    def media_reader(self,item):
        if self._reader_pid!=os.getpid():
            for r in self.readers.values():r.close()
            self.readers=OrderedDict();self._reader_pid=os.getpid()
        partition=item['partition'];r=self.readers.pop(partition,None)
        if r is None:
            directory=(self.root/partition).resolve()
            if not directory.is_relative_to(self.root):raise ValueError('Partition escapes data root')
            entry=self.document_meta['recipes'][item['recipe_id']]['datasets'][item['entry_id']]
            r=self.reader_class(directory,query_file=entry['view']['query_file'],archive_cache_size=4)
        self.readers[partition]=r
        while len(self.readers)>4:self.readers.popitem(last=False)[1].close()
        return r
    def __getitem__(self,index):
        epoch=0
        if isinstance(index,dict):epoch,index=int(index['epoch']),index['index']
        row,aug,keep=_parse_batch_index(index,augmentation_policy=self.augmentation_policy)
        if not 0<=row<len(self):raise IndexError(row)
        cached=bool(self.cache_decoded_record and self._decoded_record is not None and self._decoded_record[:2]==(os.getpid(),row))
        item=self._decoded_record[2] if cached else self.store[row]
        record=item['record'];reader=self.media_reader(item)
        self.meta=self.document_meta['recipes'][item['recipe_id']];self.task=item['task']
        if not cached:
            self._decode_record(item,reader)
            if self.cache_decoded_record:
                for value in record.values():
                    if isinstance(value,np.ndarray):value.flags.writeable=False
                self._decoded_record=(os.getpid(),row,item)
        proxy=SimpleNamespace(_point_supervision_index=SimpleNamespace(row=lambda *args:item.get('point_supervision_row')))
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,epoch,row,aug.seed]))
        sample=self._make_sample(record,item['visual_queries'],rng,aug,keep,proxy)
        if sample is None:
            # Preserve the selected frame if cropping removes every visual target.
            _,safe_aug,_=_parse_batch_index((row,.75,keep,aug.seed),augmentation_policy=self.augmentation_policy)
            sample=self._make_sample(record,item['visual_queries'],rng,safe_aug,keep,proxy)
            if sample is None:raise ValueError(f'No visible visual target in frozen record: {row}')
            sample.targets['visual_crop_fallback']=True
        sample.targets.update(source=item['source'],split=item['split'],task=item['task'],is_negative=not len(record['instance_indices']),negative_requested=item['negative_requested'])
        return sample

    def _decode_record(self,item,reader):
        record=item['record']
        from unified_grounding.image_codec import decode_rgb_primary
        from unified_grounding.dense_depth import DenseDepthIndex,decode_depth_dense
        image,_=decode_rgb_primary(reader.payload(record['media']['rgb']),record['media']['rgb'])
        try:record['rgb']=np.asarray(image).copy()
        finally:image.close()
        if self.query_surface_xyz:
            record['depth_m']=record['depth_valid_mask']=None
            spec=record['media'].get('depth')
            if spec is not None:
                if spec['encoding']!='png_u16' or spec['depth_semantics']!='camera_z_m':raise ValueError('Unsupported native depth')
                with Image.open(io.BytesIO(reader.payload(spec))) as im:depth=np.asarray(im).copy()
                record['depth_m']=depth.astype(np.float32)*spec['scale_m_per_unit'];record['depth_valid_mask']=depth!=spec['invalid_value']
            if reader._dense_depth_index is None:reader._dense_depth_index=DenseDepthIndex(reader.root,len(reader._offsets['media_index.jsonl']))
            dense=reader._dense_depth_index.row(record['query']['media_row'],record['media'],record['annotation'])
            spec=dense['depth_dense'] if dense else None;record['depth_dense_spec']=spec;record['depth_dense_m']=record['depth_dense_valid_mask']=None
            if spec is not None:record['depth_dense_m'],record['depth_dense_valid_mask']=decode_depth_dense(reader.payload(spec),spec)


def build_multiformat_worldground3d_dataset(meta_path, **kwargs):
    recipe = read_recipe(meta_path)
    dataset = FrozenRecordDataset if recipe.get('_frozen') else MultiformatWorldGround3DDataset
    return dataset(meta_path=recipe, **kwargs)
