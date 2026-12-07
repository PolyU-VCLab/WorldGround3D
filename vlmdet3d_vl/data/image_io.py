# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

import io
import os
import tarfile
import threading
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Any

from PIL import Image

from worldground3d.data.prompts import format_category_prompt


_TAR_CACHE_LIMIT = 8
_RANGED_TAR_FD_CACHE_LIMIT = 32
_VIRTUAL_PREFIXES = ("tar://", "tar+range://")
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_GROUNDING3D_DATA_ROOT = str(
    (_REPO_ROOT.parent / "data" / "ug3d_omni3d_final").resolve()
)


class _ThreadLocalTarCache(threading.local):
    def __init__(self) -> None:
        super().__init__()
        self.pid: int | None = None
        self.handles: OrderedDict[str, tarfile.TarFile] = OrderedDict()


_TAR_CACHE = _ThreadLocalTarCache()


class _ThreadLocalRangedTarCache(threading.local):
    def __init__(self) -> None:
        super().__init__()
        self.pid: int | None = None
        self.file_descriptors: OrderedDict[str, int] = OrderedDict()


_RANGED_TAR_CACHE = _ThreadLocalRangedTarCache()


def is_virtual_image_path(path: Any) -> bool:
    return isinstance(path, str) and path.startswith(_VIRTUAL_PREFIXES)


def resolve_image_path(root: str | None, image_path: Any) -> Any:
    if not isinstance(image_path, str):
        return image_path
    if (
        root in (None, "")
        or is_virtual_image_path(image_path)
        or os.path.isabs(image_path)
    ):
        return image_path
    return os.path.join(root, image_path)


def _get_tar_handle(tar_path: str) -> tarfile.TarFile:
    tar_path = _remap_local_data_path(tar_path)
    _ensure_tar_cache_process()
    handles = _TAR_CACHE.handles
    if tar_path in handles:
        handle = handles.pop(tar_path)
        handles[tar_path] = handle
        return handle

    handle = tarfile.open(tar_path, "r")
    handles[tar_path] = handle
    while len(handles) > _TAR_CACHE_LIMIT:
        _, evicted = handles.popitem(last=False)
        evicted.close()
    return handle


def read_tar_member_bytes(tar_path: str, member_name: str) -> bytes:
    """Read one local tar member through the worker-local bounded cache."""
    handle = _get_tar_handle(tar_path)
    member = handle.extractfile(member_name)
    if member is None:
        raise FileNotFoundError(
            f"missing tar member {member_name!r} in {tar_path!r}"
        )
    return member.read()


def _ensure_tar_cache_process() -> None:
    """Discard handles inherited from another process after ``fork``."""
    pid = os.getpid()
    if _TAR_CACHE.pid == pid:
        return
    for handle in _TAR_CACHE.handles.values():
        handle.close()
    _TAR_CACHE.handles.clear()
    _TAR_CACHE.pid = pid


def _ensure_ranged_tar_cache_process() -> None:
    """Discard ranged-read descriptors inherited from another process."""
    pid = os.getpid()
    if _RANGED_TAR_CACHE.pid == pid:
        return
    for file_descriptor in _RANGED_TAR_CACHE.file_descriptors.values():
        os.close(file_descriptor)
    _RANGED_TAR_CACHE.file_descriptors.clear()
    _RANGED_TAR_CACHE.pid = pid


def _remap_local_data_path(path: str) -> str:
    data_root = os.environ.get("GROUNDING3D_DATA_ROOT", _DEFAULT_GROUNDING3D_DATA_ROOT)
    legacy_root = os.environ.get("GROUNDING3D_LEGACY_DATA_ROOT", "").rstrip("/")
    if legacy_root and (path == legacy_root or path.startswith(legacy_root + "/")):
        return data_root.rstrip("/") + path[len(legacy_root) :]
    return path


def _parse_tar_uri(path: str) -> tuple[str, str]:
    if not path.startswith("tar://"):
        raise ValueError(f"expected tar:// URI, got {path!r}")
    body = path[len("tar://") :]
    return body.split("::", 1)


def _open_virtual_rgb(path: str) -> Image.Image | None:
    if path.startswith("tar+range://"):
        tar_path, _member_name, byte_offset, byte_size = _parse_ranged_tar_uri(path)
        tar_path = _remap_local_data_path(tar_path)
        _ensure_ranged_tar_cache_process()
        file_descriptors = _RANGED_TAR_CACHE.file_descriptors
        file_descriptor = file_descriptors.pop(tar_path, None)
        if file_descriptor is None:
            file_descriptor = os.open(tar_path, os.O_RDONLY)
        file_descriptors[tar_path] = file_descriptor
        while len(file_descriptors) > _RANGED_TAR_FD_CACHE_LIMIT:
            _, stale_descriptor = file_descriptors.popitem(last=False)
            os.close(stale_descriptor)
        payload = os.pread(file_descriptor, byte_size, byte_offset)
        if len(payload) != byte_size:
            raise EOFError(
                "short ranged tar read for "
                f"{tar_path!r}: expected {byte_size} bytes at {byte_offset}, "
                f"got {len(payload)}"
            )
        image = Image.open(io.BytesIO(payload))
        image.load()
        return image

    if path.startswith("tar://"):
        tar_path, member_name = _parse_tar_uri(path)
        image = Image.open(io.BytesIO(read_tar_member_bytes(tar_path, member_name)))
        image.load()
        return image

    return None


def _parse_ranged_tar_uri(path: str) -> tuple[str, str, int, int]:
    """Parse ``tar+range://TAR::MEMBER::OFFSET:SIZE`` without scanning TAR."""

    if not path.startswith("tar+range://"):
        raise ValueError(f"expected tar+range:// URI, got {path!r}")
    body = path[len("tar+range://") :]
    try:
        tar_path, member_name, byte_range = body.rsplit("::", 2)
        raw_offset, raw_size = byte_range.split(":", 1)
        byte_offset = int(raw_offset)
        byte_size = int(raw_size)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "ranged tar URI must be "
            "tar+range://TAR::MEMBER::BYTE_OFFSET:BYTE_SIZE"
        ) from exc
    if not tar_path or not member_name or byte_offset < 0 or byte_size <= 0:
        raise ValueError(f"invalid ranged tar URI: {path!r}")
    return tar_path, member_name, byte_offset, byte_size


def open_rgb_image(image_or_path: Any) -> Image.Image:
    if isinstance(image_or_path, Image.Image):
        image = image_or_path
    else:
        image = _open_virtual_rgb(str(image_or_path))
        if image is None:
            image = Image.open(image_or_path)

    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])
        image = background
    return image.convert("RGB")


def normalize_multimodal_record(data_item: dict) -> dict:
    """Accept local SFT aliases while preserving upstream schema.

    Upstream uses ``gpt``/``human`` roles and a single ``image`` list containing
    conditioning images. Local tar-native records may use ``image`` directly or
    the older ``images`` alias.
    """
    data_item = deepcopy(data_item)

    if "image" not in data_item and "images" in data_item:
        images = data_item.get("images")
        data_item["image"] = list(images) if isinstance(images, list) else images

    if "conversations" not in data_item:
        query = (
            data_item.get("object_query")
            or data_item.get("category_name")
            or (data_item.get("geometry_sample") or {}).get("category_name")
        )
        if query is not None:
            data_item["conversations"] = [
                {
                    "from": "user",
                    "value": f"<image>\n{format_category_prompt(query)}",
                }
            ]

    conversations = data_item.get("conversations")
    if isinstance(conversations, list):
        for turn in conversations:
            role = turn.get("from")
            if role == "assistant":
                turn["from"] = "gpt"
            elif role == "user":
                turn["from"] = "human"

    return data_item
