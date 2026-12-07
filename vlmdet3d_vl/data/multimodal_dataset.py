# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
import json
import math
import os
from copy import deepcopy
from typing import Any, Dict, List

import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset, get_worker_info

from vlmdet3d.core.context import global_context as gpc
from vlmdet3d.utils.logger import get_logger
from vlmdet3d_vl.data.constants import (
    IGNORE_INDEX,
    IMG_CONTEXT_TOKEN,
    IMG_START_TOKEN,
    IMG_END_TOKEN,
    image_token_strings,
)
from vlmdet3d_vl.data.dataset import (
    WeightedConcatDataset,
    build_transform,
    preprocess_vlmdet3d,
    dynamic_preprocess_native_resolution,
)
from vlmdet3d_vl.data.image_io import (
    normalize_multimodal_record,
    open_rgb_image,
    resolve_image_path,
)
from vlmdet3d_vl.data.geometry_targets import (
    extract_geometry_batch_from_inline_2d_sample,
    extract_geometry_batch_from_tar_sample,
    is_inline_2d_only_geometry_sample,
    resize_geometry_batch_to_image_size,
)

from .dataset_interleaved_iterable import (
    IGNORE_TOKEN_ID,
    PackedDataset,
    concat_pad_data_collator,
    InterleavedDataset,
    ImageTextPairDataset,
    internevo_collate_fn,
)
import mmap
from io import TextIOWrapper

# global llm logger
logger = get_logger(__file__)


def _reserved_image_token_strings() -> tuple[str, ...]:
    return (
        IMG_CONTEXT_TOKEN,
        IMG_START_TOKEN,
        IMG_END_TOKEN,
    )


def _as_annotation_list(annotation):
    if isinstance(annotation, str):
        return [annotation]
    if isinstance(annotation, list) and all(
        isinstance(item, str) for item in annotation
    ):
        return annotation
    raise ValueError(
        f"annotation must be a path string or list of path strings, got {annotation!r}"
    )


def _count_jsonl_rows(path: str) -> int:
    with open(path, "rb") as handle:
        return sum(1 for _ in handle)


def seconds_to_minutes_secondswithdot(seconds):
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{int(minutes):02d}:{secs:05.2f}"


def seconds_to_minutes_seconds(seconds):
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{int(minutes):02d}:{int(secs):02d}"


class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(
        self,
        template_name,
        meta,
        tokenizer,
        tcs_loader,
        num_image_token,
        data_rank,
        data_world_size,
        distributed_mode,
        ds_name=None,
        image_size=224,
        is_train=True,
        training_stage=False,
        pad2square=False,
        group_by_length=False,
        force_shuffle=False,
        dynamic_image_size=False,
        dynamic_image_version=None,
        use_thumbnail=False,
        min_dynamic_patch=1,
        max_dynamic_patch=12,
        max_num_frame=128,
        min_num_frame=1,
        max_dynamic_images=4,
        max_multi_image_dynamic_patch=12,
        sampling_method="rand",
        repeat_time=1,
        random_seed=0,
        normalize_type="imagenet",
        type_id=None,
        type2typeid=None,
        language=None,
    ):
        super().__init__()
        assert not group_by_length, "Group length not support anymore"

        self.tokenizer = tokenizer
        self.template_name = template_name
        self.num_image_token = num_image_token
        if gpc.is_rank_for_log():
            logger.info(f"[Dataset] num_image_token: {num_image_token}")
            logger.info(f"[Dataset] dynamic_image_size: {dynamic_image_size}")
            logger.info(f"[Dataset] use_thumbnail: {use_thumbnail}")
            logger.info(
                f"[Dataset] min_dynamic_patch: {min_dynamic_patch}, max_dynamic_patch: {max_dynamic_patch}"
            )
            logger.info("Formatting inputs...Skip in lazy mode")

        self.ds_name = ds_name
        self.image_size = image_size
        self.is_train = is_train
        # ``is_train`` controls image augmentation and may intentionally be
        # false for training recipes. Keep the train/eval data contract
        # separate so auxiliary GT text is never inferred from augmentation.
        self.training_stage = bool(training_stage)
        self.pad2square = pad2square
        self.max_num_frame = max_num_frame
        self.min_num_frame = min_num_frame
        self.sampling_method = sampling_method

        # parameters for distributed training
        self.data_rank = data_rank
        self.data_world_size = data_world_size
        self.worker_id = None
        self.worker_state_key = None
        self.worker_distribued = False
        self.distributed_mode = distributed_mode

        self.dataset_type = "pair"
        self.max_num_images = 1
        self.max_tokens = tokenizer.model_max_length

        self.root = meta["root"]
        self.cached_data_dict = {}
        self.tcs_loader = tcs_loader
        self.group_by_length = group_by_length
        self.force_shuffle = force_shuffle
        self.dynamic_image_size = dynamic_image_size
        self.dynamic_image_version = dynamic_image_version
        if self.dynamic_image_version is None:
            self.dynamic_image_version = "native_resolution"
        self.use_thumbnail = use_thumbnail
        self.min_dynamic_patch = min_dynamic_patch
        self.max_dynamic_patch = max_dynamic_patch
        self.max_dynamic_images = max_dynamic_images
        self.max_multi_image_dynamic_patch = max_multi_image_dynamic_patch

        # parameters for native resolution
        self.patch_size = gpc.config.data.get("patch_size", 16)
        self.downsample_ratio = gpc.config.data.get("down_sample_ratio", 0.5)
        self.max_pixels = gpc.config.data.get("max_pixels", 4096 * 4096)
        self.min_pixels = gpc.config.data.get("min_pixels", 256 * 256)

        self.normalize_type = normalize_type

        self._state_dict = {}

        self.meta = meta

        self.annotation_files = _as_annotation_list(meta["annotation"])
        self.annotation_file = self.annotation_files[0]

        raw_length = meta.get("length")
        if raw_length is None:
            raw_length = sum(_count_jsonl_rows(path) for path in self.annotation_files)
            if gpc.is_rank_for_log():
                logger.info(
                    f"[Dataset] inferred length={raw_length} for {ds_name} "
                    f"from {len(self.annotation_files)} annotation file(s)"
                )

        self.length = math.ceil(float(raw_length) * meta["repeat_time"])

        self.repeat_time = repeat_time

        self.raw_data = []

        self.type_id = type_id
        self.type2typeid = type2typeid
        self.typeid2type = {typeid: type for type, typeid in type2typeid.items()}

        image_context_token, _, _ = image_token_strings()
        self.image_context_token_id = self.tokenizer.convert_tokens_to_ids(
            image_context_token
        )
        self.language = language

        self._state_dict = {"file_shift": 0, "bytes_offset": 0, "line_shift": 0}

        if self.group_by_length:
            raise NotImplementedError

        if self.template_name == "vlmdet3d-chat":
            preprocess_function = preprocess_vlmdet3d
        else:
            raise ValueError(f"template_name {self.template_name}")

        self.preprocess_function = preprocess_function
        self.dataset_replacement = gpc.config.dataset_replacement
        self._geometry_input_intrinsics_keep_prob = 1.0
        self._geometry_depth_box_filter = True
        self._geometry_resize_aug_scales = (1.0,)
        self._geometry_resize_aug_enabled = False
        # Build the line-offset index up-front (main process) when index-shuffle
        # is enabled, so forked data-loader workers inherit it via copy-on-write
        # instead of each re-scanning the annotation files.
        try:
            _shuffle_mode = str(gpc.config.data.get("train_shuffle_mode", "off"))
        except Exception:
            _shuffle_mode = "off"
        if _shuffle_mode == "index":
            try:
                self._ensure_line_index()
            except Exception as e:
                logger.warning(f"[{self.ds_name}] failed to pre-build line index: {e}")

    def load_state_dict(self, state_dict):
        self._state_dict.update(state_dict)

    def _get_mmap(self, data_path):

        assert data_path.endswith(".jsonl") or data_path.endswith(".txt")
        f = open(data_path, "rb")  # pylint: disable=consider-using-with
        try:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        except ValueError as e:
            print(f"Meet ValueError when loading {data_path}", flush=True)
            raise e
        self.handles = [f, mm]
        return self.handles[-1]

    def __len__(self):
        return self.length

    def find_closest_aspect_ratio(self, aspect_ratio, target_ratios, width, height):
        best_ratio_diff = float("inf")
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff:
                if area > 0.5 * self.image_size * self.image_size * ratio[0] * ratio[1]:
                    best_ratio = ratio
        return best_ratio

    def rand_offset(self, margin):
        """Randomly generate crop offset.

        Args:
            margin (Tuple[int, int]): The upper bound for the offset generated
                randomly.

        Returns:
            Tuple[int, int]: The random offset for the crop.
        """
        margin_h, margin_w = margin
        offset_h = np.random.randint(0, margin_h + 1)
        offset_w = np.random.randint(0, margin_w + 1)

        return offset_h, offset_w

    def _fixed_scale_size(
        self,
        size,
        scale,
    ):
        """Rescale a size by a ratio.

        Args:
            size (tuple[int]): (w, h).
            scale (float | tuple(float)): Scaling factor.

        Returns:
            tuple[int]: scaled size.
        """
        if isinstance(scale, (float, int)):
            scale = (scale, scale)
        w, h = size
        # don't need o.5 offset
        return int(w * float(scale[0])), int(h * float(scale[1]))

    def check_i2t_data(self, data_item, image_path_list):
        image_count = 0
        for conv in data_item["conversations"]:
            if conv["from"] == "human":
                if any(
                    keyword in conv["value"]
                    for keyword in _reserved_image_token_strings()
                ):
                    return False, image_count
                image_count += conv["value"].count("<image>")
            # model round
            elif conv["from"] == "gpt":
                if any(
                    keyword in conv["value"]
                    for keyword in [
                        *_reserved_image_token_strings(),
                        "<image>",
                    ]
                ):
                    return False, image_count
        return True, image_count

    def check_pure_text_data(self, data_item):
        for conv in data_item["conversations"]:
            if any(
                keyword in conv["value"]
                for keyword in [
                    *_reserved_image_token_strings(),
                    "<image>",
                ]
            ):
                return False
        return True

    def multi_modal_get_item(self, data_item):  # NOTE:
        # for debug
        # data_item = {"image": ["image1.png"]*8, "conversations": [{"from": "human", "value": "A<image>A<image>A"}, {"from": "gpt", "value": "B<image>B<image>"}, {"from": "human", "value": "A<image>"}, {"from": "gpt", "value": "B<image>"}, {"from": "human", "value": "A"}, {"from": "gpt", "value": "<image><image>"}]}
        # self.type_id = 5
        data_item = normalize_multimodal_record(data_item)
        geometry_batch = self._load_geometry_batch(data_item)

        if (
            self.dynamic_image_size
            and self.dynamic_image_version == "native_resolution"
        ):
            assert (
                not self.pad2square
            ), "pad2square is not supported for native resolution"
            transform = build_transform(
                is_train=self.is_train,
                input_size=self.image_size,
                pad2square=self.pad2square,
                normalize_type=self.normalize_type,
                resize=False,
            )
        else:
            transform = build_transform(
                is_train=self.is_train,
                input_size=self.image_size,
                pad2square=self.pad2square,
                normalize_type=self.normalize_type,
            )

        geometry_resize_scale = self._sample_geometry_resize_scale(geometry_batch)

        if "image" in data_item:
            if isinstance(data_item["image"], list):
                image_path_list = data_item["image"]
            else:
                image_path_list = [data_item["image"]]
        else:
            image_path_list = data_item["images"]

        image_size_list = data_item.get("image_sizes")
        if image_size_list is None:
            image_size_list = [None] * len(image_path_list)
        elif len(image_size_list) != len(image_path_list):
            raise ValueError(
                f"image_sizes length must match image length, got {len(image_size_list)} "
                f"vs {len(image_path_list)}"
            )

        if len(image_path_list) == 1:
            for conv in data_item["conversations"]:
                if conv["from"] == "human":
                    if "<image>" not in conv["value"]:
                        conv["value"] = "<image>\n" + conv["value"]
                    break

        valid_data, img_count = self.check_i2t_data(data_item, image_path_list)
        if not valid_data:
            assert False, f"invalid data, {data_item}"
        if img_count == 0:
            return self.pure_text_get_item(data_item)
        if img_count != len(image_path_list):
            assert False, f"invalid data, {data_item}"
        assert len(image_size_list) == len(
            image_path_list
        ), f"Mismatch between number of image files ({len(image_path_list)}) and image_sizes ({len(image_size_list)})"
        images, num_tiles = [], []
        num_image = len(image_path_list)
        geometry_resize_aug_active = bool(
            geometry_batch is not None
            and self._geometry_resize_aug_enabled
            and self.training_stage
        )
        geometry_resize_from_canonical_1000 = bool(
            geometry_batch is not None
            and geometry_batch.get("resize_2d_targets_to_loaded_image", False)
        )
        if geometry_resize_from_canonical_1000 and self.pad2square:
            # Direct full-frame resize preserves normalized coordinates, but
            # padding introduces a translation that this compact annotation
            # format cannot reconstruct without the decoded source size.
            raise ValueError(
                "inline 0-1000 geometry targets do not support pad2square"
            )
        if (
            geometry_resize_aug_active or geometry_resize_from_canonical_1000
        ) and num_image != 1:
            raise ValueError(
                "geometry resize/target alignment requires exactly one image, "
                f"got {num_image}"
            )
        geometry_source_size = None
        if geometry_resize_aug_active and not geometry_resize_from_canonical_1000:
            geometry_source_size = torch.as_tensor(
                geometry_batch["image_size"],
                dtype=torch.float32,
            ).reshape(-1)
            if geometry_source_size.numel() != 2:
                raise ValueError(
                    "geometry batch image_size must contain width and height"
                )
        for image_path, image_size_override in zip(image_path_list, image_size_list):
            try:
                image_path = resolve_image_path(self.root, image_path)

                if self.tcs_loader is not None:
                    image = self.tcs_loader(image_path)
                else:
                    image = open_rgb_image(image_path)
                if geometry_source_size is not None:
                    expected_source_size = tuple(
                        int(value) for value in geometry_source_size.tolist()
                    )
                    if tuple(image.size) != expected_source_size:
                        raise ValueError(
                            "geometry annotation/image size mismatch before resize: "
                            f"annotation={expected_source_size}, image={tuple(image.size)}"
                        )
                if image_size_override is not None:
                    if (
                        not isinstance(image_size_override, (list, tuple))
                        or len(image_size_override) != 2
                    ):
                        raise ValueError(
                            "image_sizes entries must be None or [width, height], "
                            f"got {image_size_override!r}"
                        )
                    target_w, target_h = [int(v) for v in image_size_override]
                    size_factor = int(self.patch_size / self.downsample_ratio)
                    if (
                        target_w <= 0
                        or target_h <= 0
                        or target_w % size_factor != 0
                        or target_h % size_factor != 0
                    ):
                        raise ValueError(
                            f"exact image size {(target_w, target_h)!r} must be positive "
                            f"and divisible by {size_factor}"
                    )
                    image = image.resize((target_w, target_h))
            except Exception as e:
                # Do NOT swallow and continue: if we keep going, `image` still
                # holds the PREVIOUS iteration's image (stale, wrong size), which
                # later gets used as-is and crashes patchification. Re-raise so the
                # outer handler skips this whole sample cleanly.
                logger.warning(
                    f"[{self.ds_name}] Fail to load image (task_id="
                    f"{data_item.get('task_id')}) {image_path}: {e}"
                )
                raise

            if self.dynamic_image_size:
                if self.dynamic_image_version == "native_resolution":
                    if (
                        image_size_override is not None
                        and geometry_resize_scale == 1.0
                    ):
                        patch = image
                    else:
                        patch = dynamic_preprocess_native_resolution(
                            image,
                            min_pixels=self.min_pixels,
                            max_pixels=(
                                self.max_pixels
                                if num_image == 1
                                else max(
                                    min(
                                        self.max_pixels,
                                        (self.max_tokens - 3072) * 32 * 32 // num_image,
                                    ),
                                    self.min_pixels,
                                )
                            ),
                            size_factor=int(self.patch_size / self.downsample_ratio),
                            resize_scale=geometry_resize_scale,
                        )
                    images.append(patch)
                    w, h = patch.size
                    num_tiles.append(
                        int(w * h // self.patch_size**2 * self.downsample_ratio**2)
                    )
                else:
                    raise NotImplementedError(
                        f"dynamic_image_version must be 'native_resolution', got {self.dynamic_image_version!r}"
                    )
            else:
                images.append(image)
                num_tiles.append(1)

        if geometry_resize_aug_active or geometry_resize_from_canonical_1000:
            geometry_batch = resize_geometry_batch_to_image_size(
                geometry_batch,
                images[0].size,
            )

        if (
            self.dynamic_image_size
            and self.dynamic_image_version == "native_resolution"
        ):
            pixel_values = [transform(image) for image in images]
        else:
            pixel_values = [transform(image) for image in images]
            pixel_values = torch.stack(pixel_values)
            assert sum(num_tiles) == len(
                pixel_values
            ), f"{sum(num_tiles)=}, {len(pixel_values)=}"
        num_patches = len(pixel_values)

        if not self.dynamic_image_size:
            assert all(
                num_patches == 1 for num_patches in num_tiles
            ), f"The number of patches should be 1, but got {num_tiles}."

        if (
            self.dynamic_image_size
            and self.dynamic_image_version == "native_resolution"
        ):
            num_image_tokens = [num_tile for num_tile in num_tiles]
        else:
            num_image_tokens = [
                self.num_image_token * num_tile for num_tile in num_tiles
            ]
        if self.template_name == "vlmdet3d-chat":
            ret = self.preprocess_function(
                self.template_name,
                deepcopy(data_item),
                self.tokenizer,
                num_image_tokens,
                use_packed_ds=True,
                ds_name=self.ds_name,
                num_image=num_image,
                cfg_drop=False,
                truncation=False,
            )
        else:
            ret = self.preprocess_function(
                self.template_name,
                [deepcopy(data_item["conversations"])],
                self.tokenizer,
                num_image_tokens,
                group_by_length=self.group_by_length,
                use_packed_ds=True,
                ds_name=self.ds_name,
                num_image=num_image,
            )

        assert (ret["input_ids"][0] == self.image_context_token_id).sum() == sum(
            num_image_tokens
        ), f"image tokens are truncated, this dataset is {self.ds_name} {(ret['input_ids'][0] ==self.image_context_token_id).sum()} != {sum(num_image_tokens)}"

        if self.dynamic_image_version == "native_resolution":
            assert isinstance(
                pixel_values, list
            ), f"pixel_values should be a list, but got {type(pixel_values)}"

        ret = dict(
            input_ids=ret["input_ids"][0],
            labels=ret["labels"][0],
            detection_attention_mask=ret.get("detection_attention_mask", None)[0]
            if ret.get("detection_attention_mask") is not None
            else None,
            text_pos_masks=ret.get("text_pos_masks", None)[0]
            if ret.get("text_pos_masks") is not None
            else None,
            pixel_values=pixel_values,
            image_flags=torch.tensor([1] * num_patches, dtype=torch.long),
        )
        self._attach_geometry_fields(ret, data_item, geometry_batch=geometry_batch)

        return ret

    def video_get_item(self, data_item):
        if self.dynamic_image_version == "native_resolution":
            assert (
                not self.pad2square
            ), "pad2square is not supported for native resolution"
            transform = build_transform(
                is_train=self.is_train,
                input_size=self.image_size,
                pad2square=self.pad2square,
                normalize_type=self.normalize_type,
                resize=False,
            )
        else:
            transform = build_transform(
                is_train=self.is_train,
                input_size=self.image_size,
                pad2square=self.pad2square,
                normalize_type=self.normalize_type,
            )

        for i, conv in enumerate(data_item["conversations"]):
            if conv["from"] == "human":
                if "<video>" not in conv["value"]:
                    data_item["conversations"][i]["value"] = (
                        "<video>\n" + data_item["conversations"][i]["value"]
                    )
                break

        video_file = data_item["video"]
        video_path = (
            os.path.join(self.root, video_file) if self.root is not None else video_file
        )

        clip = data_item.get("clip", None)
        image_list, video_duration, video_fps, sample_fps, sample_timestamp = (
            self.tcs_loader(
                video_path,
                image_type="video",
                max_num_frames=self.max_num_frame,
                min_num_frames=self.min_num_frame,
                sample=self.sampling_method,
                clip=clip,
            )
        )
        if video_duration:
            temporal_instruction = f"The time range of this video is [00:00-{seconds_to_minutes_seconds(video_duration)}], and the following is a series of {len(image_list)} frames sampled at {round(sample_fps,1)} FPS.\n"
            assert len(image_list) == len(sample_timestamp)
            special_tokens = "\n".join(
                [
                    f"{seconds_to_minutes_secondswithdot(frame_time)}]:<image>"
                    for i, frame_time in enumerate(sample_timestamp)
                ]
            )
            special_tokens = temporal_instruction + special_tokens
        else:
            special_tokens = "\n".join(
                ["Frame{}:<image>".format(i + 1) for i in range(len(image_list))]
            )

        if data_item["conversations"][0]["from"] == "human":
            data_item["conversations"][0]["value"] = data_item["conversations"][0][
                "value"
            ].replace("<video>\n", special_tokens)
        else:
            data_item["conversations"][1]["value"] = data_item["conversations"][1][
                "value"
            ].replace("<video>\n", special_tokens)

        raw_images = []
        num_patches_per_image = []
        pixel_values = []
        num_image_tokens = []

        for image in image_list:
            raw_images.append(image)
            if self.dynamic_image_size and len(image_list) <= self.max_dynamic_images:
                if self.dynamic_image_version == "native_resolution":
                    patch = dynamic_preprocess_native_resolution(
                        image,
                        max_pixels=(
                            self.max_pixels
                            if len(image_list) == 1
                            else self.max_pixels * 2 // len(image_list)
                        ),
                        size_factor=int(self.patch_size / self.downsample_ratio),
                    )
                    patches = [patch]
                    w, h = patch.size
                    num_image_tokens.append(
                        int(w * h // self.patch_size**2 * self.downsample_ratio**2)
                    )
                else:
                    raise NotImplementedError
            else:
                if (
                    self.dynamic_image_size
                    and self.dynamic_image_version == "native_resolution"
                ):
                    patch = dynamic_preprocess_native_resolution(
                        image,
                        max_pixels=512**2,
                        size_factor=int(self.patch_size / self.downsample_ratio),
                    )
                    patches = [patch]
                    w, h = patch.size
                    num_image_tokens.append(
                        int(w * h // self.patch_size**2 * self.downsample_ratio**2)
                    )
                else:
                    patches = [image]
            num_patches_per_image.append(len(patches))
            pixel_values.extend([transform(patch) for patch in patches])
        if self.dynamic_image_version != "native_resolution":
            pixel_values = torch.stack(pixel_values)
        num_patches = len(pixel_values)

        if self.dynamic_image_version != "native_resolution":
            num_image_tokens = [
                self.num_image_token * num_patches
                for num_patches in num_patches_per_image
            ]
        if self.template_name == "vlmdet3d-chat":
            ret = self.preprocess_function(
                self.template_name,
                deepcopy(data_item),
                self.tokenizer,
                num_image_tokens,
                use_packed_ds=True,
                ds_name=self.ds_name,
                num_image=num_patches,
            )
        else:
            ret = self.preprocess_function(
                self.template_name,
                [deepcopy(data_item["conversations"])],
                self.tokenizer,
                num_image_tokens,
                group_by_length=self.group_by_length,
                use_packed_ds=True,
                ds_name=self.ds_name,
                num_image=num_patches,
            )

        assert (ret["input_ids"][0] == self.image_context_token_id).sum() == sum(
            num_image_tokens
        ), (
            f"video tokens are truncated, this dataset is {self.ds_name} "
            + "{(ret['input_ids'][0] ==self.image_context_token_id).sum()} != {sum(num_image_tokens)}"
        )

        ret = dict(
            input_ids=ret["input_ids"][0],
            labels=ret["labels"][0],
            detection_attention_mask=ret.get("detection_attention_mask", None)[0]
            if ret.get("detection_attention_mask") is not None
            else None,
            text_pos_masks=ret.get("text_pos_masks", None)[0]
            if ret.get("text_pos_masks") is not None
            else None,
            pixel_values=pixel_values,
            image_flags=torch.tensor([1] * num_patches, dtype=torch.long),
        )
        return ret

    def pure_text_get_item(self, data_item):  # NOTE:
        valid_data = self.check_pure_text_data(data_item)
        if not valid_data:
            assert False, f"invalid data, {data_item}"

        if self.dynamic_image_version == "native_resolution":
            pixel_values = []
            num_patches = 0
        else:
            images = [
                Image.new("RGB", (self.image_size, self.image_size), (255, 255, 255)),
            ]
            transform = build_transform(
                is_train=self.is_train,
                input_size=self.image_size,
                pad2square=self.pad2square,
                normalize_type=self.normalize_type,
            )
            pixel_values = [transform(image) for image in images]
            pixel_values = torch.stack(pixel_values)
            num_patches = len(pixel_values)
            assert (
                num_patches == 1
            ), f"The number of patches should be 1, but got {num_patches}."

        if self.template_name == "vlmdet3d-chat":
            ret = self.preprocess_function(
                self.template_name,
                deepcopy(data_item),
                self.tokenizer,
                [None],
                text_only=True,
                use_packed_ds=True,
                ds_name=self.ds_name,
                num_image=0,
            )
        else:
            ret = self.preprocess_function(
                self.template_name,
                [deepcopy(data_item["conversations"])],
                self.tokenizer,
                [None],
                text_only=True,
                group_by_length=self.group_by_length,
                use_packed_ds=True,
                ds_name=self.ds_name,
                num_image=0,
            )
        ret = dict(
            input_ids=ret["input_ids"][0],
            labels=ret["labels"][0],
            detection_attention_mask=ret.get("detection_attention_mask", None)[0]
            if ret.get("detection_attention_mask") is not None
            else None,
            text_pos_masks=ret.get("text_pos_masks", None)[0]
            if ret.get("text_pos_masks") is not None
            else None,
            pixel_values=pixel_values,
            image_flags=torch.tensor([0] * num_patches, dtype=torch.long),
            source=ret.get("source", ""),
        )
        self._attach_geometry_fields(ret, data_item)
        return ret

    def _load_geometry_batch(self, data_item):
        geometry_sample = data_item.get("geometry_sample")
        if geometry_sample is None:
            return None
        if is_inline_2d_only_geometry_sample(geometry_sample):
            return extract_geometry_batch_from_inline_2d_sample(geometry_sample)
        return extract_geometry_batch_from_tar_sample(
            geometry_sample,
            depth_box_filter=self._geometry_depth_box_filter,
        )

    def _sample_geometry_resize_scale(self, geometry_batch) -> float:
        """Sample one full-frame native-resolution scale per geometry sample."""

        if (
            geometry_batch is None
            or not self.training_stage
            or not getattr(self, "_geometry_resize_aug_enabled", False)
        ):
            return 1.0
        scales = tuple(getattr(self, "_geometry_resize_aug_scales", (1.0,)))
        if len(scales) == 1:
            return float(scales[0])
        return float(random.choice(scales))

    def _attach_geometry_fields(self, ret, data_item, geometry_batch=None):
        if geometry_batch is None:
            geometry_batch = self._load_geometry_batch(data_item)
        if geometry_batch is None:
            return
        camera_intrinsics = torch.as_tensor(
            geometry_batch["camera_intrinsics"], dtype=torch.float32
        )
        if tuple(camera_intrinsics.shape) != (3, 3):
            raise ValueError(
                "geometry camera_intrinsics must have shape [3,3], got "
                f"{tuple(camera_intrinsics.shape)}"
            )
        has_valid_intrinsics = bool(torch.isfinite(camera_intrinsics).all()) and (
            float(camera_intrinsics[0, 0]) > 1e-6
            and float(camera_intrinsics[1, 1]) > 1e-6
        )
        ret["camera_intrinsics"] = camera_intrinsics.unsqueeze(0)
        ret["image_size"] = geometry_batch["image_size"].unsqueeze(0)
        ret["targets"] = geometry_batch["targets"]
        ret["geometry_loss_mask"] = geometry_batch["geometry_loss_mask"]
        keep_prob = self._geometry_input_intrinsics_keep_prob
        keep_intrinsics = has_valid_intrinsics
        # ``is_train`` controls image augmentation and is deliberately false
        # in several training recipes.  Calibration dropout is supervision
        # policy, so key it off the actual train/eval stage instead; otherwise
        # ``input_intrinsics_keep_prob`` silently becomes 1.0 whenever data
        # augmentation is disabled.
        if self.training_stage and has_valid_intrinsics:
            keep_intrinsics = keep_prob >= 1.0 or (
                keep_prob > 0.0 and random.random() < keep_prob
            )
        ret["input_camera_intrinsics_mask"] = torch.tensor([keep_intrinsics], dtype=torch.bool)
        geometry_sample = data_item.get("geometry_sample")
        if geometry_sample is not None:
            ret["geometry_samples"] = [geometry_sample]

    def _enable_worker_distributed(self):
        if (
            self.distributed_mode
            and not self.worker_distribued
            and self.worker_id is not None
        ):
            self.worker_distribued = True

            if self.data_rank == 0:
                logger.info(
                    f"worker_distributed is enabled, {self.num_workers=}, dataset length {self.length}"
                )

    def get_sample(self, line) -> Dict[str, torch.Tensor]:

        try:
            line = line.decode("utf-8")
            data_item = json.loads(line)
        except Exception as e:
            logger.info(
                f"[{self.ds_name}] [Worker id {self.worker_id}] Encounting Error with {type(e)} \n Error message: {e}"
            )
            return None
        try:
            if "image" in data_item or "images" in data_item:
                ret = self.multi_modal_get_item(data_item)
            elif (
                "video" in data_item
                and data_item["video"] is not None
                and data_item["video"] != ""
            ):
                ret = self.video_get_item(data_item)
            else:
                ret = self.pure_text_get_item(data_item)
            # skip all turncated data
            ### TODO comment to ignore skip, cut in split buffer
            if len(ret["input_ids"]) > self.max_tokens:
                raise ValueError(
                    f"Too Long Sample, Skip: {self.ds_name}  [Worker id {self.worker_id}] "
                    f"[Length {len(ret['input_ids'])}]"
                )
            if (ret["labels"] == IGNORE_TOKEN_ID).all():
                sample_conv = "|-|".join(
                    [c["value"] for c in data_item["conversations"]]
                )
                raise ValueError(
                    f"Do not have valid value in sample target in dataset {self.ds_name} {sample_conv}"
                )

            if (
                len(ret["input_ids"]) == 0
                or len(ret["labels"]) == 0
                or len(ret["input_ids"]) != len(ret["labels"])
            ):
                # do not have
                # sample_conv = '|-|'.join([c['value'] for c in data_item['conversations']])
                raise ValueError(
                    f"Empty data {self.ds_name}  [Worker id {self.worker_id}] {data_item}"
                )

            # add type ids

            ret["type_ids"] = torch.zeros_like(ret["input_ids"]) + self.type_id

        except Exception as e:
            if isinstance(e, IndexError):
                logger.exception(e)
            # import traceback; traceback.print_exc()
            # if gpc.is_rank_for_log():
            if self.ds_name not in [
                "coyo1_caption",
                "coyo2_caption",
                "laion400m1_caption",
                "laion400m2_caption",
                "laioncoco_caption",
                "WikiWeb2M-train-single-image",
                "WikiWeb2M-train-multi-image",
                "wukong_ocr_zh_bak",
            ]:
                data_path = "null"
                tmp_root = "" if self.root is None else self.root
                if "image" in data_item:
                    if isinstance(data_item["image"], list):
                        data_path = [
                            os.path.join(tmp_root, item) for item in data_item["image"]
                        ]
                    else:
                        data_path = os.path.join(tmp_root, data_item["image"])

                logger.info(
                    f"[{self.ds_name}] [Worker id {self.worker_id}] skip data with image {data_path} for exception(first 200 char): {str(e)[:200]}"
                )

            return None

        return ret

    def reset(
        self,
    ):
        # reset
        self._state_dict = {
            "file_shift": 0,
            "bytes_offset": 0,
            "line_shift": 0,  # 用于整体的文件行数计数
        }

    def _load_or_build_line_offsets(self, path):
        """Return an int64 array of byte offsets for every line in ``path``.

        ``offsets[i]`` is the start byte of line i and ``offsets[i+1]`` its end,
        so line i bytes are ``mm[offsets[i]:offsets[i+1]]`` and there are
        ``len(offsets) - 1`` lines. The last element equals the file size and is
        used to validate the on-disk cache (``<path>.lineidx.npy``).
        """
        idx_path = path + ".lineidx.npy"
        size = os.path.getsize(path)
        if os.path.exists(idx_path):
            try:
                arr = np.load(idx_path)
                if arr.ndim == 1 and len(arr) >= 1 and int(arr[-1]) == size:
                    return arr.astype(np.int64, copy=False)
            except Exception:
                pass
        offsets = [0]
        with open(path, "rb") as f:
            for _ in iter(f.readline, b""):
                offsets.append(f.tell())
        arr = np.asarray(offsets, dtype=np.int64)
        try:
            # NOTE: np.save appends ".npy" if the name does not already end with
            # it, so the temp name MUST end with ".npy" for os.replace to find it.
            tmp = f"{idx_path}.tmp.{os.getpid()}.npy"
            np.save(tmp, arr)
            os.replace(tmp, idx_path)
        except Exception as e:
            logger.warning(f"[{self.ds_name}] failed to cache line index for {path}: {e}")
        return arr

    def _ensure_line_index(self):
        if getattr(self, "_line_index_ready", False):
            return
        offsets_list = [self._load_or_build_line_offsets(p) for p in self.annotation_files]
        counts = [len(a) - 1 for a in offsets_list]
        self._line_offsets_list = offsets_list
        self._line_cum = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self._total_lines = int(self._line_cum[-1])
        self._line_index_ready = True

    def _iter_index_shuffle(self, worker_id, num_workers):
        """Strict, resume-exact global shuffle via a deterministic per-epoch
        index permutation. No in-memory buffer, so a crash + resume continues
        the exact same order with zero sample loss (state is checkpointed via
        ``index_epoch`` / ``index_pos`` in ``_state_dict``)."""
        self._ensure_line_index()
        N = self._total_lines
        if N == 0:
            self.reset()
            return
        try:
            base_seed = int(gpc.config.data.get("train_shuffle_seed", 1234))
        except Exception:
            base_seed = 1234

        handles, mmaps = [], []
        for path in self.annotation_files:
            fh = open(path, "rb")
            handles.append(fh)
            mmaps.append(mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ))

        owned = np.arange(worker_id, N, num_workers, dtype=np.int64)
        epoch = int(self._state_dict.get("index_epoch", 0))
        pos = int(self._state_dict.get("index_pos", 0))
        if gpc.is_rank_for_log():
            logger.info(
                f"[{worker_id}] dataset {self.ds_name} index-shuffle enabled: "
                f"total_lines={N}, owned={len(owned)}, seed={base_seed}, "
                f"start_epoch={epoch}, start_pos={pos}"
            )
        try:
            while True:
                perm = owned.copy()
                np.random.default_rng(base_seed + 100003 * worker_id + epoch).shuffle(perm)
                n_perm = len(perm)
                while pos < n_perm:
                    g = int(perm[pos])
                    pos += 1
                    self._state_dict["index_epoch"] = epoch
                    self._state_dict["index_pos"] = pos
                    fi = int(np.searchsorted(self._line_cum, g, side="right") - 1)
                    local = g - int(self._line_cum[fi])
                    off0 = int(self._line_offsets_list[fi][local])
                    off1 = int(self._line_offsets_list[fi][local + 1])
                    line = mmaps[fi][off0:off1]
                    if self.get_sample(line):
                        yield line
                epoch += 1
                pos = 0
                self._state_dict["index_epoch"] = epoch
                self._state_dict["index_pos"] = 0
                if not self.dataset_replacement:
                    break
        finally:
            for mm in mmaps:
                try:
                    mm.close()
                except Exception:
                    pass
            for fh in handles:
                try:
                    fh.close()
                except Exception:
                    pass
        self.reset()

    def __iter__(self):  # NOTE:
        self._enable_worker_distributed()

        worker_id = 0 if get_worker_info() is None else get_worker_info().id
        num_workers = 1 if get_worker_info() is None else get_worker_info().num_workers

        self.worker_id = worker_id = num_workers * self.data_rank + worker_id
        self.num_workers = num_workers = num_workers * self.data_world_size

        self.worker_state_key = f"work_state_{self.worker_id}"

        # Strict, resume-exact global shuffle via a deterministic index
        # permutation (no in-memory buffer, no sample loss across resume).
        try:
            shuffle_mode = str(gpc.config.data.get("train_shuffle_mode", "off"))
        except Exception:
            shuffle_mode = "off"
        if shuffle_mode == "index":
            yield from self._iter_index_shuffle(worker_id, num_workers)
            return

        repeat_time = math.ceil(self.repeat_time)  # 文件需要打开的次数
        total_file_visits = repeat_time * len(self.annotation_files)

        file_shift = self._state_dict["file_shift"]

        if file_shift >= total_file_visits:
            # the dataset should have been used up
            self.reset()
            raise StopIteration

        # Streaming shuffle buffer: the annotation files are grouped by source
        # dataset / frame, and each worker reads its modulo-shard in file order,
        # so without shuffling the model sees one block at a time. A reservoir
        # buffer randomizes emission order on the fly. Because a worker's shard
        # spans the whole file, a buffer >= shard length gives a near-global
        # shuffle. Disabled when train_shuffle_buffer_size <= 0.
        try:
            shuffle_buffer_size = int(gpc.config.data.get("train_shuffle_buffer_size", 0))
        except Exception:
            shuffle_buffer_size = 0
        shuffle_buffer = []
        shuffle_rng = None
        if shuffle_buffer_size > 0:
            try:
                base_seed = int(gpc.config.data.get("train_shuffle_seed", 1234))
            except Exception:
                base_seed = 1234
            # Derive the epoch from the checkpointed file_shift so that the
            # per-epoch seed is stable across resume (file_shift is restored
            # from the checkpoint, an in-memory counter would not be).
            shuffle_epoch = file_shift // max(len(self.annotation_files), 1)
            shuffle_rng = random.Random(base_seed + 100003 * worker_id + shuffle_epoch)
            if gpc.is_rank_for_log():
                logger.info(
                    f"[{worker_id}] dataset {self.ds_name} streaming shuffle enabled: "
                    f"buffer_size={shuffle_buffer_size}, seed={base_seed}, epoch={shuffle_epoch}"
                )

        for file_idx in range(file_shift, total_file_visits):
            annotation_file = self.annotation_files[
                file_idx % len(self.annotation_files)
            ]
            file: TextIOWrapper = self._get_mmap(annotation_file)
            file.seek(0, 0)
            relative_offset = self._state_dict["bytes_offset"] - file.tell()
            assert (
                relative_offset >= 0
            ), f"Invalid offset {relative_offset} in file {annotation_file}"
            file.seek(relative_offset, 1)

            line_offset = -1  # 用于文件内部计数
            for line_offset, line in enumerate(iter(file.readline, b"")):
                old_bytes_offset = self._state_dict["bytes_offset"]
                old_line_shift = self._state_dict["line_shift"]

                self._state_dict["bytes_offset"] = file.tell()
                self._state_dict["line_shift"] += 1
                file.madvise(mmap.MADV_DONTNEED, 0, file.tell())

                if old_line_shift % num_workers == worker_id:
                    # next_sample = self.get_sample(line)
                    # if next_sample is not None:
                    #     next_sample['meta_info'] = deepcopy(self._state_dict)
                    #     yield next_sample
                    # yield string instead of sample to save memory usage
                    if self.get_sample(line):
                        if shuffle_buffer_size > 0:
                            if len(shuffle_buffer) >= shuffle_buffer_size:
                                swap_idx = shuffle_rng.randrange(len(shuffle_buffer))
                                out_line = shuffle_buffer[swap_idx]
                                shuffle_buffer[swap_idx] = line
                                yield out_line
                            else:
                                shuffle_buffer.append(line)
                        else:
                            yield line

                if (
                    self._state_dict["line_shift"] >= self.length
                    and not self.dataset_replacement
                ):
                    break

            # if gpc.is_rank_for_log():
            #     logger.info(f"[{worker_id}] dataset {self.ds_name} datafile {self.annotation_file} has been used up for {file_idx} time & the end line is {self._state_dict['line_shift']}")

            self._state_dict["file_shift"] += 1
            self._state_dict["bytes_offset"] = 0

            if (
                self._state_dict["line_shift"] >= self.length
                and not self.dataset_replacement
            ):
                break

        # flush any lines still held in the shuffle buffer
        if shuffle_buffer_size > 0 and shuffle_buffer:
            shuffle_rng.shuffle(shuffle_buffer)
            for out_line in shuffle_buffer:
                yield out_line
            shuffle_buffer = []

        # if gpc.is_rank_for_log():
        logger.info(f"[{worker_id}] dataset {self.ds_name} has been ran out of!!!")

        self.reset()
        raise StopIteration


def get_dataset_type_ids_map(ds_collections, type_id_offset):
    ds_name_list = list(ds_collections.keys())
    mm_type_id_version = gpc.config.data.get("mm_type_id_version", "v0")
    ds2typeid = {}
    type2typeid = {}
    if mm_type_id_version == "v0":
        type2typeid = {
            "multimodal": type_id_offset,
            "nlp_sft": type_id_offset + 1,
            "mm_interleaved": type_id_offset + 2,
        }
        for ds_name in ds_name_list:
            if ds_collections[ds_name].get("dataset_type", None) == "interleaved":
                ds2typeid[ds_name] = type2typeid["mm_interleaved"]

            elif ds_collections[ds_name].get("task", None) is not None:
                task = ds_collections[ds_name]["task"]
                if task in {"und", "understanding"}:
                    task_name = "multimodal"
                else:
                    raise ValueError(
                        f"unsupported task={task!r} in {ds_name}; "
                        "this checkout only supports understanding/geometry data"
                    )
                ds2typeid[ds_name] = type2typeid[task_name]

            elif (
                ds_collections[ds_name]["root"] or ds_collections[ds_name]["root"] == ""
            ):
                ds2typeid[ds_name] = type2typeid["multimodal"]
            else:
                assert (
                    ds_collections[ds_name]["root"] is None
                ), "should be None for nlp sft data"
                ds2typeid[ds_name] = type2typeid["nlp_sft"]
    else:
        raise NotImplementedError

    return ds2typeid, type2typeid


def build_datasets(
    data_args,
    tokenizer,
    tcs_loader,
    num_image_token,
    data_rank,
    data_world_size,
    distributed_mode,
    group_by_length=False,
    force_shuffle=False,
    dynamic_image_version=None,
    dynamic_image_size=False,
    use_thumbnail=False,
    min_dynamic_patch=1,
    max_dynamic_patch=6,
    min_num_frame=8,
    max_num_frame=24,
    data_augment=True,
    training_stage=False,
    type_id_offset=0,
    normalize_type="imagenet",
):
    datasets = []
    lengths = []

    if gpc.is_rank_for_log():
        print(
            f"Please note...  max_num_frame: {max_num_frame}, min_num_frame: {min_num_frame}"
        )

    with open(data_args.meta_path) as file:
        ds_collections = json.load(file)

    ds2typeid, type2typeid = get_dataset_type_ids_map(
        ds_collections, type_id_offset=type_id_offset
    )

    paired_data = []
    paired_data_length = []
    cc_data = []
    cc_data_length = []
    plain_pair_data = []
    plain_pair_data_length = []

    if group_by_length:
        group_by_length = False
        if gpc.is_rank_for_log():
            logger.info(f"set group_by_length to False")

    for ds_idx, ds_name in enumerate(ds_collections.keys()):
        repeat_time = ds_collections[ds_name]["repeat_time"]

        if gpc.is_rank_for_log():
            logger.info(f"Add dataset:{ds_name}")

        if ds_collections[ds_name].get("dataset_type", None) == "interleaved":
            dataset_cls = InterleavedDataset
            # override some parameters
            dataset = dataset_cls(
                template_name="vlmdet3d-plain",  # use plain style for cc data
                meta=ds_collections[ds_name],
                tokenizer=tokenizer,
                tcs_loader=tcs_loader,
                ds_name=ds_name,
                data_rank=data_rank,
                data_world_size=data_world_size,
                num_image_token=num_image_token,
                image_size=data_args.force_image_size,
                is_train=False,
                pad2square=data_args.pad2square,
                group_by_length=group_by_length,
                dynamic_image_size=dynamic_image_size,  # for simplicity, we disable dynamic image size for interleaved dataset
                dynamic_image_version=dynamic_image_version,
                use_thumbnail=use_thumbnail,
                min_dynamic_patch=min_dynamic_patch,
                max_dynamic_patch=(
                    max_dynamic_patch
                    if "max_dynamic_patch" not in ds_collections[ds_name]
                    else ds_collections[ds_name]["max_dynamic_patch"]
                ),
                max_num_images=data_args.num_images_expected,
                image_switch_prob=ds_collections[ds_name].get("image_switch_prob", 0),
                type_id=ds2typeid[ds_name],
                repeat_time=ds_collections[ds_name]["repeat_time"],  # 新增
                normalize_type=normalize_type,
            )
            cc_data.append(dataset)
            cc_data_length.append(dataset.dataset_weight)

        elif ds_collections[ds_name].get("dataset_type", None) == "plain_pair":
            dataset_cls = ImageTextPairDataset
            dataset = dataset_cls(
                template_name="vlmdet3d-plain",  # use plain style for cc data
                meta=ds_collections[ds_name],
                tokenizer=tokenizer,
                tcs_loader=tcs_loader,
                ds_name=ds_name,
                data_rank=data_rank,
                data_world_size=data_world_size,
                num_image_token=num_image_token,
                image_size=data_args.force_image_size,
                is_train=False,
                pad2square=data_args.pad2square,
                group_by_length=group_by_length,
                dynamic_image_size=False,  # for simplicity, we disable dynamic image size for laion dataset, since usually it's now the first stage
                use_thumbnail=False,
                min_dynamic_patch=min_dynamic_patch,
                max_dynamic_patch=max_dynamic_patch,
                max_num_images=data_args.num_images_expected,
                image_switch_prob=ds_collections[ds_name].get("image_switch_prob", 0),
                type_id=ds2typeid[ds_name],
                normalize_type=normalize_type,
            )
            plain_pair_data.append(dataset)
            plain_pair_data_length.append(dataset.dataset_weight)

        else:
            # NOTE:
            dataset_cls = LazySupervisedDataset
            dataset = dataset_cls(
                template_name=data_args.conv_style,
                meta=ds_collections[ds_name],
                tokenizer=tokenizer,
                tcs_loader=tcs_loader,
                data_rank=data_rank,
                data_world_size=data_world_size,
                distributed_mode=distributed_mode,
                ds_name=ds_name,
                num_image_token=num_image_token,
                image_size=data_args.force_image_size,
                is_train=data_augment,
                training_stage=training_stage,
                pad2square=data_args.pad2square,
                group_by_length=group_by_length,
                force_shuffle=force_shuffle,
                dynamic_image_size=dynamic_image_size,
                dynamic_image_version=dynamic_image_version,
                use_thumbnail=use_thumbnail,
                min_dynamic_patch=min_dynamic_patch,
                max_dynamic_patch=(
                    max_dynamic_patch
                    if "max_dynamic_patch" not in ds_collections[ds_name]
                    else ds_collections[ds_name]["max_dynamic_patch"]
                ),
                min_num_frame=min_num_frame,
                max_num_frame=max_num_frame,
                repeat_time=ds_collections[ds_name]["repeat_time"],
                random_seed=ds_idx,
                type_id=ds2typeid[ds_name],
                type2typeid=type2typeid,
                language=ds_collections[ds_name].get("language", None),
                normalize_type=normalize_type,
            )
            paired_data.append(dataset)
            paired_data_length.append(len(dataset))

        if gpc.is_rank_for_log():
            if hasattr(dataset, "__len__"):
                logger.info(
                    f"build dataset finished:{ds_name} with length: {len(dataset)}"
                )
            else:
                logger.info(
                    f"build dataset finished:{ds_name} with sampling weight: {dataset.dataset_weight}"
                )

    return (
        paired_data,
        cc_data,
        plain_pair_data,
        paired_data_length,
        cc_data_length,
        plain_pair_data_length,
        list(type2typeid.keys()),
    )


def image_pair_collator(
    features,
    max_item_length: int,
    img_start_token_id: int,
    img_token_id: int,
    img_end_token_id: int,
    ignored_token_ids: List[int],
    pad_id=0,
):
    if not isinstance(features, list):
        features = [features]

    # TODO: input_ids will be pad when len(features) > 1
    assert len(features) == 1

    indexes = []
    cu_seqlens = []

    num_padding_tokens = 0
    for feat in features:
        data_index = torch.ones_like(feat["input_ids"])
        curr_cu_seqlens, curr_indexes, curr_image_con_flags, _ = (
            PackedDataset.get_cu_seqlens_and_indexes(
                data_index=data_index,
                input_ids=feat["input_ids"],
                labels=None,  # FIXME: fix it.
                image_flags=feat["image_flags"],
                img_start_token_id=img_start_token_id,
                img_token_id=img_token_id,
                img_end_token_id=img_end_token_id,
                ignored_token_ids=ignored_token_ids,
                len2weight=None,  # FIXME: fix it.
            )
        )

        if curr_cu_seqlens[-1] < max_item_length:
            curr_cu_seqlens.append(max_item_length)
            curr_indexes.extend(list(range(max_item_length - curr_cu_seqlens[-2])))

        feat["image_con_flags"] = curr_image_con_flags
        indexes.append(torch.tensor(curr_indexes, dtype=torch.long))
        cu_seqlens.append(torch.tensor(curr_cu_seqlens, dtype=torch.int32))

        num_padding_tokens += max_item_length - feat["input_ids"].size(0)

    batch, labels = concat_pad_data_collator(
        features=features, max_item_length=max_item_length, pad_id=pad_id
    )
    input_ids = batch.pop("input_ids")
    batch.pop("detection_attention_mask", None)
    batch.pop("text_pos_masks", None)
    images = [batch.pop("pixel_values")]
    image_flags = [batch.pop("image_flags")]
    image_con_flags = [batch.pop("image_con_flags")]

    batch.pop("attention_mask", None)
    batch.pop("position_ids", None)
    for k in batch:
        logger.warning(f"{k=} is ignored in batch")

    batch_new = {
        "input_ids": input_ids,
        "images": images,
        "image_flags": image_flags,
        "image_con_flags": image_con_flags,
        "cu_seqlens": cu_seqlens,
        "indexes": indexes,
        "type_ids": torch.zeros_like(input_ids),
        "num_padding_tokens": num_padding_tokens,
        # 'worker_state_key_list': worker_state_key_list,
        # 'worker_state_dict_list': worker_state_dict_list,
    }

    assert labels.ndim == 2
    labels = torch.cat(
        [
            labels[:, 1:],
            torch.full(size=(labels.size(0), 1), fill_value=IGNORE_TOKEN_ID),
        ],
        dim=1,
    )
    return batch_new, labels
