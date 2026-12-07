"""Portable, read-only category targets bound to the current training package."""
import hashlib
import json
import os
from pathlib import Path
from collections import OrderedDict

import numpy as np

import msgpack

SCHEMA = 'groundverse_category_2d_overlay_v2'


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class CategoryBoxOverlay:
    def __init__(self, root, package_root, entries):
        self.root = Path(root).resolve()
        manifest_path = self.root / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if manifest['schema'] != SCHEMA:
            raise ValueError('unsupported category annotation overlay')
        if manifest['package_sha256'] != file_sha256(Path(package_root) / 'PACKAGE.json'):
            raise ValueError('category annotation overlay belongs to another data package')
        self.identity = file_sha256(manifest_path)
        self.partitions = {}
        for entry in entries:
            key = entry['source'] + '/' + entry['split']
            spec = manifest['partitions'][key]
            path = (self.root / spec['partition']).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError('overlay path escapes root')
            for filename, digest in spec['files'].items():
                file = (path / filename).resolve()
                if not file.is_relative_to(path) or file_sha256(file) != digest:
                    raise ValueError('category annotation overlay checksum mismatch')
            if file_sha256(Path(package_root) / entry['partition'] / 'annotation_index.jsonl') != spec['annotation_index_sha256']:
                raise ValueError('category annotation overlay index mismatch')
            self.partitions[key] = path
        self._indices = {}
        self._archives = OrderedDict()
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_indices'], state['_archives'], state['_pid'] = {}, OrderedDict(), None
        return state

    def _record(self, annotation):
        if self._pid != os.getpid():
            for stream in self._archives.values():
                stream.close()
            self._indices, self._archives = {}, OrderedDict()
            self._pid = os.getpid()
        key = annotation['source'] + '/' + annotation['split']
        root = self.partitions[key]
        if key not in self._indices:
            offsets = np.load(root / 'annotation_index.jsonl.lineidx.npy', mmap_mode='r', allow_pickle=False)
            with (root / 'annotation_index.jsonl').open('rb') as stream:
                ids = [json.loads(line)['media_id'] for line in stream]
            if offsets.dtype != np.int64 or offsets.ndim != 1 or len(offsets) != len(ids) or len(set(ids)) != len(ids):
                raise ValueError('invalid overlay annotation index')
            self._indices[key] = dict(zip(ids, map(int, offsets)))
        offset = self._indices[key].get(annotation['media_id'])
        if offset is None:
            raise ValueError('annotation missing from category overlay')
        with (root / 'annotation_index.jsonl').open('rb') as stream:
            stream.seek(offset)
            row = json.loads(stream.readline())
        if row['schema'] != SCHEMA or row['media_id'] != annotation['media_id']:
            raise ValueError('overlay index identity mismatch')
        spec = row['payload']
        relative, member, span = spec['uri'].removeprefix('tar+range://').split('::')
        if member != spec['member'] or span != f"{spec['byte_offset']}:{spec['byte_size']}":
            raise ValueError('overlay payload URI mismatch')
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError('overlay archive escapes partition')
        stream = self._archives.pop(path, None)
        if stream is None:
            stream = path.open('rb')
        self._archives[path] = stream
        if len(self._archives) > 8:
            self._archives.popitem(last=False)[1].close()
        stream.seek(spec['byte_offset'])
        payload = stream.read(spec['byte_size'])
        if len(payload) != spec['byte_size']:
            raise ValueError('truncated overlay annotation')
        return msgpack.unpackb(payload, raw=False)

    def targets(self, annotation):
        record = self._record(annotation)
        if record['image_size_wh'] != annotation['image_size_wh']:
            raise ValueError('overlay image size mismatch')
        # IDs, not ordering, bind each target to its unchanged 3D instance.
        targets = {item['instance_id']: item for item in record['instances']}
        ids = [item['instance_id'] for item in annotation['instances']]
        if len(targets) != len(ids) or set(targets) != set(ids):
            raise ValueError('overlay instance identity mismatch')
        return [targets[i] for i in ids]
