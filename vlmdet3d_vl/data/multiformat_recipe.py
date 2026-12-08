"""Small, torch-free reader for single-file category/visual/referring recipes."""
from __future__ import annotations

import hashlib
import json
import math
import os
import zlib
from pathlib import Path

OMNI3D_SOURCES = frozenset({'kitti', 'nuscenes', 'sunrgbd', 'hypersim', 'arkitscenes', 'objectron'})
RECIPE_SCHEMA = 'worldground3d_recipe'
TASK_SCHEMA = 'worldground3d_task_recipe'


def read_recipe(path):
    from .frozen_records import header, read_index, resolve_indexed_path
    path = resolve_indexed_path(path)
    frozen = header(path)
    if frozen is not None:
        receipt, _ = read_index(path, frozen)
        return dict(frozen, _path=str(path), _sha256=receipt['annotation_sha256'], _frozen=True)
    meta = json.loads(path.read_text())
    if meta.get('schema') == RECIPE_SCHEMA and meta.get('sampling_mode') == 'frozen':
        return _read_frozen_recipe(meta, path)
    _expand_category_pools(meta, path.parent)
    identity = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    if meta.get('schema') == RECIPE_SCHEMA:
        _read_mixture(meta)
    elif meta.get('schema') == TASK_SCHEMA and 'tasks' not in meta:
        _validate_task(meta)
    else:
        raise ValueError(f'Unsupported training recipe: {path}')
    meta['_path'] = str(path)
    meta['_sha256'] = identity
    for child, _ in meta.get('_children', ()):
        child['_path'] = str(path)
    return meta


def _read_frozen_recipe(meta, path):
    annotations = Path(meta['annotations'])
    if annotations.is_absolute() or '..' in annotations.parts or not annotations.name:
        raise ValueError('annotations must name a file relative to the data root')
    counts = {}
    for task in meta['tasks']:
        for dataset in task['datasets']:
            key = '|'.join((dataset['source'], dataset['split'], task['task']))
            samples = dataset['samples']
            if key in counts or type(samples) is not int or samples < 1:
                raise ValueError(f'Invalid frozen recipe sample count for {key}')
            counts[key] = samples
    rows = sum(counts.values())
    budget = meta['budget']
    if not rows or rows != budget['rows'] or rows != budget['padded_rows']:
        raise ValueError('Frozen recipe task counts do not match its row budget')
    batch = budget['global_batch']
    if type(batch) is not int or batch < 1 or math.ceil(rows / batch) != budget['steps']:
        raise ValueError('Frozen recipe batch size and step budget disagree')
    return dict(meta, epoch_samples=rows, _counts=counts, _frozen=True,
                _path=str(path), _sha256=meta['annotation_sha256'])


def _expand_category_pools(meta, directory):
    """Replace ``category_pool: "<source>/<split>"`` references with the shared pool lists."""
    reference = meta.pop('category_pools', None)
    pools = json.loads((directory / reference).read_text()) if reference else {}
    for item in meta.get('tasks', [meta]):
        for entry in item.get('datasets', ()):
            if isinstance(entry.get('category_pool'), str):
                entry['category_pool'] = pools[entry['category_pool']]


def _read_mixture(meta):
    mode = meta.get('sampling_mode', 'weighted')
    if mode not in ('weighted', 'budgeted'):
        raise ValueError('sampling_mode must be weighted or budgeted')
    if mode == 'budgeted' and 'epoch_size' in meta:
        raise ValueError('budgeted recipe size is determined by task repeats')
    if not meta.get('tasks'):
        raise ValueError('mixed recipe requires tasks')
    fraction = float(meta.get('fraction', 1))
    if not 0 < fraction <= 1:
        raise ValueError('fraction must be in (0,1]')
    defaults = dict(meta.get('defaults', {}), seed=int(meta.get('seed', 42)), fraction=fraction)
    children = []
    for item in meta['tasks']:
        if mode == 'budgeted' and (type(item.get('repeat')) is not int or item['repeat'] < 1):
            raise ValueError('budgeted tasks require a positive integer repeat')
        weight = float(item.get('weight', 1))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError('task weights must be finite and positive')
        child = dict(defaults, **{k: v for k, v in item.items() if k not in ('repeat', 'weight')})
        _validate_task(child)
        child['_sha256'] = hashlib.sha256(json.dumps(child, sort_keys=True).encode()).hexdigest()
        children.append((child, weight))
    meta['_children'] = children


def _validate_task(meta):
    if meta.get('task') not in ('category', 'visual_prompt', 'referring'):
        raise ValueError('task must be category, visual_prompt or referring')
    if not meta.get('datasets'):
        raise ValueError('recipe needs explicitly supplied datasets')
    if not 0 < float(meta.get('fraction', 1)) <= 1:
        raise ValueError('fraction must be in (0,1]')
    for entry in meta['datasets']:
        training_split = entry['split'] == 'train' or entry['split'].startswith('train_')
        omni3d_val = (entry['source'] in OMNI3D_SOURCES and entry['split'] == 'val'
                     and 'val' in meta.get('allowed_splits', [])
                     and 'val' not in meta.get('exclude_splits', []))
        if not (training_split or omni3d_val):
            raise ValueError('training recipes allow only train splits or explicitly enabled Omni3D val; never test')
        if meta['task'] == 'category' and entry['source'] == 'ca1m':
            raise ValueError('CA1M category is not enabled')
        if meta['task'] == 'category' and entry['source'] == 'wilddet3d':
            if entry['split'] != 'train_essential' or meta.get('partial_3d_supervision') is not True:
                raise ValueError('WildDet3D category requires essential and partial-3D supervision')
        if meta['task'] == 'visual_prompt' and entry['source'] in ('openimages_v6', 'object365'):
            raise ValueError('2D-only sources cannot be used for visual training')
        keep = float(entry.get('keep_probability', 1))
        if not 0 < keep <= 1:
            raise ValueError('keep_probability must be in (0,1]')
    if meta.get('omni3d_2d_policy', 'package') not in ('package', 'overlay'):
        raise ValueError('unknown omni3d_2d_policy')
    if meta.get('omni3d_quality_policy', 'package') not in ('package', 'balanced'):
        raise ValueError('unknown omni3d_quality_policy')
    if meta.get('category_other_class_policy', 'background') not in ('background', 'ignore'):
        raise ValueError('unknown category_other_class_policy')
    sampling = meta.get('sampling', {})
    negative_ratio = float(sampling.get('negative_to_positive_ratio', 0))
    if not math.isfinite(negative_ratio) or negative_ratio < 0:
        raise ValueError('negative_to_positive_ratio must be finite and nonnegative')
    if not 0 <= float(sampling.get('point_probability', .5)) <= 1:
        raise ValueError('point_probability must be in [0,1]')
    if meta['task'] == 'visual_prompt':
        limits = sampling['prompts_per_image']
        if not 1 <= int(limits['min']) <= int(limits['max']) <= 100:
            raise ValueError('visual prompt count must be within [1,100]')
    if meta['task'] == 'referring' and meta.get('referring', {}).get('enabled') is not True:
        raise ValueError('referring requires an explicitly enabled, user-supplied view')
    for settings in [meta.get('depth_input', {})] + [x.get('depth_input', {}) for x in meta['datasets']]:
        if type(settings.get('enabled', False)) is not bool:
            raise ValueError('depth_input.enabled must be a JSON boolean')
        if settings.get('enabled', False):
            raise ValueError('Depth image input has been removed; use RGB with surface-point supervision')


def find_task(meta, task):
    matches = [child for child, _ in meta['_children'] if child['task'] == task]
    if len(matches) != 1:
        raise ValueError(f'expected exactly one {task} task, found {len(matches)}')
    return matches[0]


def subsample_indices(meta, entry, count, kind):
    """Sorted positions of the deterministic ``fraction`` subset of ``count`` rows, or None for all."""
    fraction = float(meta.get('fraction', 1))
    if fraction >= 1:
        return None
    import numpy as np
    key = zlib.crc32(f"{meta['task']}/{entry['partition']}/{kind}".encode())
    rng = np.random.default_rng(np.random.SeedSequence([int(meta.get('seed', 42)), key]))
    return np.sort(rng.choice(count, math.floor(count * fraction), replace=False)).astype(np.int64)


def partition_size(meta, entry):
    fraction = float(meta.get('fraction', 1))
    if meta['task'] == 'visual_prompt':
        return math.floor(int(entry['frames']) * fraction)
    selected = math.floor(int(entry['view']['selected_query_rows']) * fraction)
    positives = math.floor(selected * float(entry.get('keep_probability', 1)))
    ratio = float(meta.get('sampling', {}).get('negative_to_positive_ratio', 0)) if meta['task'] == 'category' else 0
    return positives + math.floor(positives * ratio)


def recipe_size(meta):
    if meta.get('_frozen'):
        return int(meta['epoch_samples'])
    if '_children' in meta:
        if meta.get('sampling_mode') == 'budgeted':
            size = sum(recipe_size(child) * item['repeat']
                       for (child, _), item in zip(meta['_children'], meta['tasks']))
            multiple = int(meta.get('pad_to_multiple', 1))
            if multiple < 1:
                raise ValueError('pad_to_multiple must be positive')
            size = math.ceil(size / multiple) * multiple
        else:
            size = int(meta.get('epoch_size', sum(recipe_size(child) for child, _ in meta['_children'])))
    else:
        size = sum(partition_size(meta, entry) for entry in meta['datasets'])
    if size <= 0:
        raise ValueError('training recipe is empty')
    return size


def package_root(meta, override=None):
    if '_children' in meta:
        roots = {package_root(child, override) for child, _ in meta['_children']}
        if len(roots) != 1:
            raise ValueError('mixed recipe children must use the same package root')
        return roots.pop()
    value = override or os.environ.get(meta.get('package_root_env', 'GROUNDING_TRAINING_DATA_ROOT'))
    if not value:
        raise ValueError('Set GROUNDING_TRAINING_DATA_ROOT to the unified data package')
    root = Path(value).expanduser().resolve()
    actual = hashlib.sha256((root/'PACKAGE.json').read_bytes()).hexdigest()
    if actual != meta['package_sha256']:
        raise ValueError('recipe PACKAGE.json identity does not match data root')
    return root
