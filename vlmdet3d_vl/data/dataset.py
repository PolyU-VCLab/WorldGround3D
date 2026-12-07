# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.
# Uses `LabelSmoother` ignore-index from HuggingFace transformers
# (HuggingFace Inc., Apache-2.0).
import copy
import io
import math
import os
import cv2
import random
import re
import sys
from typing import Dict, List

import imageio
import numpy as np
import torch
import transformers
from PIL import Image
from torch.utils.data import ConcatDataset, WeightedRandomSampler
from transformers.trainer_pt_utils import LabelSmoother

from vlmdet3d.core.context import global_context as gpc
from vlmdet3d.utils.logger import get_logger
from vlmdet3d_vl.data.constants import (
    BOX_END_TOKEN,
    BOX_START_TOKEN,
    IMG_CONTEXT_TOKEN,
    IMG_END_TOKEN,
    IMG_START_TOKEN,
    QUAD_END_TOKEN,
    QUAD_START_TOKEN,
    REF_END_TOKEN,
    REF_START_TOKEN,
    image_token_strings,
)
from vlmdet3d_vl.data.image_io import open_rgb_image

# NOTE: all data is assumed to live on the local filesystem.
# Object-storage (petrel / aoss / s3://) loading paths have been removed.

logger = get_logger(__name__, logging_level="info")

FIRST_ECHO = {}
IGNORE_TOKEN_ID = LabelSmoother.ignore_index


_ALL_IMAGE_TOKEN_STRINGS = (
    IMG_CONTEXT_TOKEN,
    IMG_START_TOKEN,
    IMG_END_TOKEN,
)


def _token_ids(tokenizer, text: str, **kwargs) -> List[int]:
    encoded = tokenizer(
        text,
        return_attention_mask=False,
        add_special_tokens=False,
        **kwargs,
    )
    ids = encoded["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def _image_marker_spans(text: str) -> List[tuple[int, int]]:
    spans = []
    for marker in _ALL_IMAGE_TOKEN_STRINGS:
        start = 0
        while True:
            start = text.find(marker, start)
            if start < 0:
                break
            end = start + len(marker)
            spans.append((start, end))
            start = end
    return spans


def _user_content_token_mask(
    tokenizer,
    *,
    prefix: str,
    content: str,
    suffix: str,
    full_ids: List[int],
) -> List[bool]:
    """Align a strict user-content mask to unchanged whole-turn tokenization."""
    if not content or not full_ids:
        return [False] * len(full_ids)

    full_text = f"{prefix}{content}{suffix}"
    content_start = len(prefix)
    content_end = content_start + len(content)
    marker_spans = _image_marker_spans(full_text)

    # Fast tokenizers expose exact source spans. Keep any token overlapping
    # natural-language content, then explicitly remove every visual marker.
    # The original no-offset tokenization remains authoritative for input_ids.
    try:
        encoded_with_offsets = tokenizer(
            full_text,
            return_attention_mask=False,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offset_ids = encoded_with_offsets["input_ids"]
        offsets = encoded_with_offsets.get("offset_mapping")
        if hasattr(offset_ids, "tolist"):
            offset_ids = offset_ids.tolist()
        if hasattr(offsets, "tolist"):
            offsets = offsets.tolist()
        if offset_ids and isinstance(offset_ids[0], list):
            offset_ids = offset_ids[0]
        if offsets and isinstance(offsets[0], list) and offsets[0] and isinstance(offsets[0][0], list):
            offsets = offsets[0]
        if list(offset_ids) == list(full_ids) and len(offsets) == len(full_ids):
            mask = []
            for token_start, token_end in offsets:
                token_start = int(token_start)
                token_end = int(token_end)
                keep = token_end > content_start and token_start < content_end
                if keep and any(
                    token_end > marker_start and token_start < marker_end
                    for marker_start, marker_end in marker_spans
                ):
                    keep = False
                mask.append(bool(keep))
            return mask
    except (KeyError, TypeError, ValueError, NotImplementedError):
        pass

    # Slow-tokenizer fallback. Exact prefix/suffix matches are common because
    # chat and vision delimiters are registered special tokens. At a rare BPE
    # boundary merge, include the crossing token so no instruction text is
    # dropped, while keeping all unambiguously wrapper-only tokens disabled.
    prefix_ids = _token_ids(tokenizer, prefix)
    prefix_content_ids = _token_ids(tokenizer, f"{prefix}{content}")
    common_prefix = 0
    for left, right in zip(full_ids, prefix_ids):
        if left != right:
            break
        common_prefix += 1
    content_token_start = (
        len(prefix_ids)
        if full_ids[: len(prefix_ids)] == prefix_ids
        else common_prefix
    )
    if full_ids[: len(prefix_content_ids)] == prefix_content_ids:
        content_token_end = len(prefix_content_ids)
    else:
        suffix_ids = _token_ids(tokenizer, suffix)
        if suffix_ids and full_ids[-len(suffix_ids) :] == suffix_ids:
            content_token_end = len(full_ids) - len(suffix_ids)
        else:
            content_token_end = min(len(full_ids), len(prefix_content_ids))
    content_token_end = max(content_token_start, content_token_end)
    mask = [
        content_token_start <= index < content_token_end
        for index in range(len(full_ids))
    ]

    # Explicitly clear visual delimiter/context sequences even for tokenizers
    # without offsets. This also removes vision_start/vision_end, which are not
    # part of the model's visual patch mask.
    for marker in _ALL_IMAGE_TOKEN_STRINGS:
        marker_ids = _token_ids(tokenizer, marker)
        if not marker_ids:
            continue
        marker_len = len(marker_ids)
        for start in range(0, len(full_ids) - marker_len + 1):
            if full_ids[start : start + marker_len] == marker_ids:
                for index in range(start, start + marker_len):
                    mask[index] = False
    return mask

from typing import Dict, List, Union
import math
FPS_MIN = 1
FPS_MAX = 4
FRAME_FACTOR = 1
FPS = 1.0
FPS_MIN_FRAMES = 1
FPS_MAX_FRAMES = 256
def round_by_factor(number: int, factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor

def ceil_by_factor(number: int, factor: int) -> int:
    """Returns the smallest integer greater than or equal to 'number' that is divisible by 'factor'."""
    return math.ceil(number / factor) * factor

def floor_by_factor(number: int, factor: int) -> int:
    """Returns the largest integer less than or equal to 'number' that is divisible by 'factor'."""
    return math.floor(number / factor) * factor

def smart_nframes(
    ele: dict,
    total_frames: int,
    video_fps: Union[int, float],
) -> int:
    """calculate the number of frames for video used for model inputs.

    Args:
        ele (dict): a dict contains the configuration of video.
            support either `fps` or `nframes`:
                - nframes: the number of frames to extract for model inputs.
                - fps: the fps to extract frames for model inputs.
                    - min_frames: the minimum number of frames of the video, only used when fps is provided.
                    - max_frames: the maximum number of frames of the video, only used when fps is provided.
        total_frames (int): the original total number of frames of the video.
        video_fps (int | float): the original fps of the video.

    Raises:
        ValueError: nframes should in interval [FRAME_FACTOR, total_frames].

    Returns:
        int: the number of frames for video used for model inputs.
    """
    assert not ("fps" in ele and "nframes" in ele), "Only accept either `fps` or `nframes`"
    if "nframes" in ele:
        nframes = round_by_factor(ele["nframes"], FRAME_FACTOR)
    else:
        fps = ele.get("fps", FPS)
        min_frames = ceil_by_factor(ele.get("min_frames", FPS_MIN_FRAMES), FRAME_FACTOR)
        max_frames = floor_by_factor(ele.get("max_frames", min(FPS_MAX_FRAMES, total_frames)), FRAME_FACTOR)
        nframes = total_frames / video_fps * fps
        nframes = min(max(nframes, min_frames), max_frames)
        nframes = round_by_factor(nframes, FRAME_FACTOR)
    if not (FRAME_FACTOR <= nframes and nframes <= total_frames):
        raise ValueError(f"nframes should in interval [{FRAME_FACTOR}, {total_frames}], but got {nframes}.")
    return nframes

def get_frame_indices(num_frames, vlen, sample="rand", fix_start=None, input_fps=1, max_num_frames=-1):
    if sample in ["rand", "middle"]:  # uniform sampling
        acc_samples = min(num_frames, vlen)
        # split the video into `acc_samples` intervals, and sample from each interval.
        intervals = np.linspace(start=0, stop=vlen, num=acc_samples + 1).astype(int)
        ranges = []
        for idx, interv in enumerate(intervals[:-1]):
            ranges.append((interv, intervals[idx + 1] - 1))
        if sample == "rand":
            try:
                frame_indices = [random.choice(range(x[0], x[1])) for x in ranges]
            except Exception:
                frame_indices = np.random.permutation(vlen)[:acc_samples]
                frame_indices.sort()
                frame_indices = list(frame_indices)
        elif fix_start is not None:
            frame_indices = [x[0] + fix_start for x in ranges]
        elif sample == "middle":
            frame_indices = [(x[0] + x[1]) // 2 for x in ranges]
        else:
            raise NotImplementedError

        if len(frame_indices) < num_frames:  # padded with last frame
            padded_frame_indices = [frame_indices[-1]] * num_frames
            padded_frame_indices[: len(frame_indices)] = frame_indices
            frame_indices = padded_frame_indices
    elif "fps" in sample:  # fps0.5, sequentially sample frames at 0.5 fps
        output_fps = float(sample[3:])
        duration = float(vlen) / input_fps
        delta = 1 / output_fps  # gap between frames, this is also the clip length each frame represents
        frame_seconds = np.arange(0 + delta / 2, duration + delta / 2, delta)
        frame_indices = np.around(frame_seconds * input_fps).astype(int)
        frame_indices = [e for e in frame_indices if e < vlen]
        if max_num_frames > 0:
            if len(frame_indices) > max_num_frames:
                frame_indices = frame_indices[:max_num_frames]
    else:
        raise ValueError
    return frame_indices


def read_frames_gif(video_path, num_frames, sample="rand", fix_start=None, min_num_frames=4):

    gif = imageio.get_reader(video_path)
    vlen = len(gif)

    t_num_frames = np.random.randint(min_num_frames, num_frames + 1)
    frame_indices = get_frame_indices(t_num_frames, vlen, sample=sample, fix_start=fix_start)
    frames = []
    for index, frame in enumerate(gif):
        if index in frame_indices:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB).astype(np.uint8)
            frame = Image.fromarray(frame)
            frames.append(frame)
    return frames


def read_frames_decord(video_path, num_frames, sample="rand", fix_start=None, clip=None, min_num_frames=4):
    from decord import VideoReader

    video_reader = VideoReader(video_path, num_threads=1)
    vlen = len(video_reader)
    fps = video_reader.get_avg_fps()
    duration = vlen / float(fps)
    if clip:
        start, end = clip
        duration = end - start
        vlen = int(duration * fps)
        start_index = int(start * fps)

    t_fps = np.random.uniform(FPS_MIN, min(FPS_MAX,fps))
    ele = {
            'fps': t_fps,
            'min_frames':min_num_frames,
            'max_frames':num_frames,
        }
    nframes = smart_nframes(ele, total_frames=vlen, video_fps=fps)
    idx = np.linspace(0, vlen - 1, nframes)  # 生成均匀分布的浮点数索引
    idx = np.round(idx)  # 将浮点数索引四舍五入为最近的整数
    frame_indices = idx.astype(int).tolist()


    if clip:
        frame_indices = [f + start_index for f in frame_indices]

    timestamps = [round(frame_idx/fps,1) for frame_idx in frame_indices]

    frames = video_reader.get_batch(frame_indices).asnumpy()  # (T, H, W, C), np.uint8
    frames = [Image.fromarray(frames[i]) for i in range(frames.shape[0])]
    ## get the real fps
    real_fps = fps
    sample_fps = len(frames)/duration

    return frames, duration, real_fps, sample_fps, timestamps


def extract_frame_number(filename):
    # Extract the numeric part from the filename using regular expressions
    match = re.search(r"_(\d+).jpg$", filename)
    return int(match.group(1)) if match else -1


def sort_frames(frame_paths):
    # Extract filenames from each path and sort by their numeric part
    return sorted(frame_paths, key=lambda x: extract_frame_number(os.path.basename(x)))


def read_frames_folder(
    video_path,
    num_frames,
    sample="rand",
    fix_start=None,
    clip=None,  # pylint: disable=W0613
    min_num_frames=4,
):
    def extract_number(file_name):
        match = re.search(r"(\d+)\.[a-zA-Z]+$", file_name)
        if match:
            return int(match.group(1))
        print("Invalid File name")
        return float("inf")  # if not found any number, return inf to ensure the file is at last

    image_list = sorted(list(os.listdir(video_path)))
    frames = sorted(image_list, key=extract_number)
    frames = [os.path.join(video_path, f) for f in frames]
    vlen = len(frames)

    t_num_frames = np.random.randint(min_num_frames, num_frames + 1)

    if vlen > t_num_frames:
        frame_indices = get_frame_indices(t_num_frames, vlen, sample=sample, fix_start=fix_start)
        frames = [frames[i] for i in frame_indices]
    # read frames
    frames = [Image.open(f).convert("RGB") for f in frames]
    return frames


class WeightedConcatDataset(ConcatDataset):
    """WeightedConcatDataset"""

    def __init__(self, datasets, weights):
        super().__init__(datasets)
        self.weights = torch.DoubleTensor(weights)
        self.total_size = sum(len(d) for d in datasets)
        self.sampler = WeightedRandomSampler(weights=self.weights, num_samples=self.total_size, replacement=True)

    def __iter__(self):
        return iter(self.sampler)

    def __len__(self):
        return self.total_size


def pil_loader(img_str):
    buff = io.BytesIO(img_str)
    img = Image.open(buff)
    return img.convert("RGB")


class TCSLoader(object):
    """Local image / video loader.

    Historically this wrapped an object-storage client (petrel / aoss); the
    repo now assumes all data lives on the local filesystem, so this just
    reads images and decodes videos from local paths. The name and the
    ``tcs_loader=`` keyword are kept for backward compatibility.
    """

    def __init__(self):
        pass

    def __call__(self, fn, image_type="image", max_num_frames=-1, min_num_frames=4, sample="rand", clip=None):
        if image_type == "image":
            return open_rgb_image(fn)

        elif image_type == "video":
            fps = None
            duration = None
            timestamps = None
            t_fps = None
            if fn.endswith('/'):
                frames = read_frames_folder(fn, num_frames=max_num_frames, min_num_frames=min_num_frames,
                                            sample=sample)
            elif fn.endswith('.gif'):
                frames = read_frames_gif(fn, num_frames=max_num_frames, min_num_frames=min_num_frames,
                                         sample=sample)
            else:
                frames, duration, fps, t_fps, timestamps = read_frames_decord(fn, num_frames=max_num_frames, min_num_frames=min_num_frames,
                                            sample=sample, clip=clip)
            return frames, duration, fps, t_fps, timestamps


def preprocess_vlmdet3d(
    template_name,
    data_item,
    tokenizer: transformers.PreTrainedTokenizer,
    num_image_token_list: List[int],
    text_only: bool = False,
    use_packed_ds: bool = True,
    padding: bool = False,
    truncation: bool = False,
    ds_name: str = None,
    num_image: int = 1,
    cfg_drop: bool = False,
) -> Dict:
    if "conversations" in data_item:  # mm_chat type    # NOTE:
        return preprocess_vlmdet3d_mm_chat(
            template_name=template_name,
            conversations=data_item["conversations"],
            tokenizer=tokenizer,
            num_image_token_list=num_image_token_list,
            text_only=text_only,
            use_packed_ds=use_packed_ds,
            padding=padding,
            truncation=truncation,
            ds_name=ds_name,
            num_image=num_image,
            cfg_drop=cfg_drop,
        )
    elif "conversation" in data_item:  # st_nlp_chat type
        return preprocess_vlmdet3d_st_nlp_chat(
            template_name=template_name,
            conversations=data_item["conversation"],
            tokenizer=tokenizer,
            num_image_token_list=num_image_token_list,
            text_only=text_only,
            use_packed_ds=use_packed_ds,
            padding=padding,
            truncation=truncation,
            ds_name=ds_name,
            num_image=num_image,
        )

    else:
        raise NotImplementedError("Wrong Data Format")

def preprocess_vlmdet3d_st_nlp_chat(
    template_name,  # pylint: disable=W0613
    conversations,
    tokenizer: transformers.PreTrainedTokenizer,
    num_image_token_list: List[int],  # pylint: disable=W0613
    text_only: bool = False,  # pylint: disable=W0613
    use_packed_ds: bool = True,  # pylint: disable=W0613
    padding: bool = False,  # pylint: disable=W0613
    truncation: bool = False,
    ds_name: str = None,  # pylint: disable=W0613
    num_image: int = 1,  # pylint: disable=W0613
):
    conv = conversations[0]
    assert "input" in conv.keys() and "output" in conv.keys()
    bos_token_id = tokenizer.bos_token_id
    eos_token_id = tokenizer.eos_token_id
    suffix = "<|im_end|>"
    suffix_as_eos = True
    sep = "\n"
    if isinstance(bos_token_id, int):
        bos_token_id = [bos_token_id]
    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]

    input_ids, labels = [], []
    next_needs_bos_token = False

    for single_turn_conversation in conversations:
        _input = single_turn_conversation.get("input", "")
        output = single_turn_conversation["output"]

        if _input:  # Process input for sft format
            input_encode = tokenizer.encode(_input, return_attention_mask=False, add_special_tokens=False)
            if next_needs_bos_token:
                input_ids += bos_token_id
                labels += [IGNORE_TOKEN_ID] * len(bos_token_id)
            input_ids += input_encode
            labels += [IGNORE_TOKEN_ID] * len(input_encode)
        else:
            if next_needs_bos_token:
                input_ids += bos_token_id
                labels += [IGNORE_TOKEN_ID] * len(bos_token_id)
        # Process output for both sft and pretrain formats
        output += suffix if _input else ""
        output_encode = tokenizer.encode(output, return_attention_mask=False, add_special_tokens=False)
        input_ids += output_encode
        labels += copy.deepcopy(output_encode)

        # Add EOS_TOKEN (with loss)
        if not suffix_as_eos:
            next_needs_bos_token = True
            input_ids += eos_token_id
            labels += copy.deepcopy(eos_token_id)
        else:
            next_needs_bos_token = False
        # Add SEP (without loss)
        if sep != "":
            sep_encode = tokenizer.encode(sep, return_attention_mask=False, add_special_tokens=False)
            input_ids += sep_encode
            labels += [IGNORE_TOKEN_ID] * len(sep_encode)

    if truncation and len(input_ids) > tokenizer.model_max_length:
        input_ids = input_ids[: tokenizer.model_max_length]
        labels = labels[: tokenizer.model_max_length]
    input_ids = torch.LongTensor([input_ids])  # [1,N] to match the before
    targets = torch.LongTensor([labels])  # [1,N] to match the before
    return dict(
        input_ids=input_ids,
        labels=targets,
        attention_mask=input_ids.ne(tokenizer.pad_token_id),
    )

def preprocess_vlmdet3d_mm_chat(     # NOTE:
    template_name,
    conversations,
    tokenizer: transformers.PreTrainedTokenizer,
    num_image_token_list: List[int],
    text_only: bool = False,
    use_packed_ds: bool = True,  # pylint: disable=W0613
    padding: bool = False,
    truncation: bool = False,
    ds_name: str = None,
    num_image: int = 1,
    cfg_drop: bool = False, # if true, we need to make sure all text except <image> is dropped including think tag
) -> Dict:
    assert not padding
    assert template_name == "vlmdet3d-chat"

    roles = {
        "human": "user",
        "user": "user",
        "system": "system",
        "knowledge": "knowledge",
        "gpt": "assistant",
        "assistant": "assistant",
        "plugin": "system name=<|plugin|>",
        "plugin-return": "environment name=<|plugin|>",
        "interpreter": "system name=<|interpreter|>",
        "interpreter-return": "environment name=<|interpreter|>",
    }
    conversation_start = "<|im_start|>"
    conversation_end = "<|im_end|>\n"
    num_image = len(num_image_token_list)
    image_token_position_random = getattr(gpc.config, "image_token_position_random", "none")
    if not text_only:
        new_conversations = []
        cur_image_idx = 0
        # NOTE:
        if image_token_position_random == "end":
            for conv in conversations:
                if conv["value"].count("<image>") == 1 and conv["value"].startswith("<image>\n"):
                    if random.random() < 0.5:
                        conv["value"] = conv["value"].replace("<image>\n", "")
                        conv["value"] = conv["value"] + "\n<image>"
        elif image_token_position_random == "random":
            for conv in conversations:
                if conv["value"].count("<image>") == 1 and conv["value"].startswith("<image>\n"):
                    if random.random() < 0.5:
                        conv["value"] = conv["value"].replace("<image>\n", "")
                        text = conv["value"]
                        pos = random.randint(0, len(text))
                        conv["value"] = text[:pos] + "\n<image>\n" + text[pos:]

        for conv in conversations:
            while "<image>" in conv["value"] and cur_image_idx < num_image:
                img_context_token, img_start_token, img_end_token = image_token_strings()
                image_tokens = (
                    f"{img_start_token}"
                    f"{img_context_token * num_image_token_list[cur_image_idx]}"
                    f"{img_end_token}"
                )
                conv["value"] = conv["value"].replace("<image>", image_tokens, 1)
                cur_image_idx += 1
            new_conversations.append(conv)
        conversations = new_conversations

        if cur_image_idx < num_image:
            print(
                f"WARNING: image flag mismatch: cur_image_idx {cur_image_idx} "
                f"vs. num_image {num_image}. This dataset is {ds_name}."
            )
            sys.stdout.flush()

    # Tokenize conversations
    tokens = []
    labels = []
    # Detection queries use only the image/instruction prefix. Assistant
    # response tokens are a train-only auxiliary branch and must never enter
    # detection-query K/V memory.
    detection_attention_mask = []
    # Proposal text conditioning is intentionally narrower than detection
    # visibility: retain only complete natural-language user content, while
    # excluding chat wrappers, system prompts, assistant targets, and every
    # visual marker embedded in a user turn.
    text_pos_masks = []

    # export config from gpc
    thinking_method = getattr(gpc.config, "thinking_method", "sys")
    st_prompt_ratio = float(getattr(gpc.config, "st_prompt_ratio", 0.0))
    rm_all_think_token = getattr(gpc.config, "rm_all_think_token", False)
    reason_prompt = 'Reason step by step and place the thought process within the <think></think> tags, and provide the final conclusion at the end.'
    st_prompt = '你是商汤科技开发的日日新融合模态大模型，中文名叫商量，英文名叫VLMDet3D，是一个有用无害的人工智能助手。'

    # 通过全局conversations判断thinking flag
    is_thinking_flag = False
    for conv in conversations:
        if conv["from"] == "system":
            if reason_prompt in conv["value"]:
                is_thinking_flag = True
                break
        if conv["from"] == "gpt":
            if  conv["value"].startswith("<think>"):
                is_thinking_flag = True
                break

    # for qwen3 thinking method, rm all reason_prompt in data
    if thinking_method == 'tag':
        if conversations[0]["from"] == "system":
            if reason_prompt in conversations[0]["value"]:
                conversations[0]["value"] = re.sub(r'(\n?)(' + re.escape(reason_prompt) + ')', '', conversations[0]["value"])
            if conversations[0]["value"] == "":
                conversations.pop(0)

    # for intermlm thinking method, add reason_prompt to system prompt
    if thinking_method == 'sys' and is_thinking_flag:
        if conversations[0]["from"] == "system":
            if reason_prompt not in conversations[0]["value"]:
                if random.random() < 0.5:
                    conversations[0]["value"] = reason_prompt + "\n" + conversations[0]["value"]
                else:
                    conversations[0]["value"] = conversations[0]["value"] + "\n" + reason_prompt
        else:
            conversations.insert(0, {"from": "system", "value": reason_prompt})

    # add default st prompt to empty system prompt
    if st_prompt_ratio > 0 and random.random() < st_prompt_ratio:
        if conversations[0]["from"] != "system":
            conversations.insert(0, {"from": "system", "value": st_prompt})
    # rm all think token
    if rm_all_think_token:  # for 冷启动，暂时删除所有think过程
        new_conversations = []
        for conv in conversations:
            if conv["from"] == "system":
                conv["value"] = re.sub(r'(\n?)(' + re.escape(reason_prompt) + ')', '', conv["value"])
            elif conv["from"] == "gpt":
                conv["value"] = conv["value"].replace("<think>\n", "").replace("\n</think>", "")
            if conv["value"] != "":
                new_conversations.append(conv)
        conversations = new_conversations

    for _, conv in enumerate(conversations):
        if conv["from"] not in roles:
            print(f"WARNING: Unknown role, skip. {conv}")
            continue
        role = roles[conv["from"]]
        content = conv["value"]
        if role != "assistant" or (role == "assistant" and conv.get("is_input", False)):
            user_prefix = f"{conversation_start}{role}\n"
            user_info = f"{user_prefix}{content}{conversation_end}"
            tokenized_user = tokenizer(user_info, return_attention_mask=False, add_special_tokens=False)["input_ids"]
            tokens.extend(tokenized_user)
            labels.extend([IGNORE_TOKEN_ID] * len(tokenized_user))
            detection_attention_mask.extend([True] * len(tokenized_user))
            is_user_turn = conv["from"] in ("human", "user")
            if is_user_turn:
                text_pos_masks.extend(
                    _user_content_token_mask(
                        tokenizer,
                        prefix=user_prefix,
                        content=content,
                        suffix=conversation_end,
                        full_ids=list(tokenized_user),
                    )
                )
            else:
                text_pos_masks.extend([False] * len(tokenized_user))
        elif role == "assistant":
            if thinking_method == 'tag' or is_thinking_flag:
                if content.startswith("<think>"):
                    assis_start = f"{conversation_start}{role}\n"
                else:
                    if cfg_drop:
                        assis_start = f"{conversation_start}{role}\n"
                    else:
                        assis_start = f"{conversation_start}{role}\n<think>\n\n</think>\n\n"
            else:
                assis_start = f"{conversation_start}{role}\n"

            tokens_assistant_start = tokenizer(assis_start, return_attention_mask=False, add_special_tokens=False)[
                "input_ids"
            ]
            tokens.extend(tokens_assistant_start)
            labels.extend([IGNORE_TOKEN_ID] * len(tokens_assistant_start))
            detection_attention_mask.extend([False] * len(tokens_assistant_start))
            text_pos_masks.extend([False] * len(tokens_assistant_start))
            assis_info = f"{content}{conversation_end}"
            tokenized_assistant = tokenizer(assis_info, return_attention_mask=False, add_special_tokens=False)[
                "input_ids"
            ]
            tokens.extend(tokenized_assistant)
            labels.extend(copy.deepcopy(tokenized_assistant))
            detection_attention_mask.extend([False] * len(tokenized_assistant))
            text_pos_masks.extend([False] * len(tokenized_assistant))
        else:
            print(f"Not processed role, skip. {conv}")
    if truncation and len(tokens) > tokenizer.model_max_length:
        tokens = tokens[: tokenizer.model_max_length]
        labels = labels[: tokenizer.model_max_length]
        detection_attention_mask = detection_attention_mask[: tokenizer.model_max_length]
        text_pos_masks = text_pos_masks[: tokenizer.model_max_length]
    input_ids = torch.LongTensor([tokens])  # [1,N] to match the before
    targets = torch.LongTensor([labels])  # [1,N] to match the before
    detection_attention_mask = torch.BoolTensor([detection_attention_mask])
    text_pos_masks = torch.BoolTensor([text_pos_masks])
    return dict(
        input_ids=input_ids,
        labels=targets,
        detection_attention_mask=detection_attention_mask,
        text_pos_masks=text_pos_masks,
        attention_mask=input_ids.ne(tokenizer.pad_token_id),
    )

def _resize_and_center_crop(pil_img: Image.Image, target_w: int, target_h: int, resample=Image.BICUBIC):
    """Resize (keeping aspect) so it fully covers target, then center-crop to (target_w, target_h)."""
    w, h = pil_img.size
    if w == 0 or h == 0:
        raise ValueError(f"Invalid image size: {pil_img.size}")

    # scale to cover
    scale = max(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    img = pil_img.resize((new_w, new_h), resample=resample)

    # center crop
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return img.crop((left, top, left + target_w, top + target_h))


def resize_crop_from_candidates(image: Image.Image, candidates, **kwargs):
    if not candidates:
        raise ValueError("`candidates` is empty.")

    resample = kwargs.get("resample", Image.BICUBIC)
    tie_break = kwargs.get("tie_break", "min_upscale")
    return_chosen = kwargs.get("return_chosen", False)

    ow, oh = image.size
    log_ratio = math.log(ow / oh)

    best = None
    best_key = None

    for cand in candidates:
        tw, th = int(cand[0]), int(cand[1])
        if tw <= 0 or th <= 0:
            continue

        aspect_err = abs(log_ratio - math.log(tw / th))

        scale = max(tw / ow, th / oh)
        new_w = ow * scale
        new_h = oh * scale
        crop_waste = (new_w * new_h) - (tw * th)

        if tie_break == "min_crop":
            secondary = crop_waste
        else:
            secondary = scale

        key = (aspect_err, secondary, tw * th)
        if best_key is None or key < best_key:
            best_key = key
            best = (tw, th)

    if best is None:
        raise ValueError("No valid (W,H) found in `candidates`.")

    out = _resize_and_center_crop(image, best[0], best[1], resample=resample)
    return (out, best) if return_chosen else out


from vlmdet3d_vl.data.image_transforms import (  # noqa: E402
    build_transform,
    dynamic_preprocess_native_resolution,
    preprocess_pixel_values,
)
