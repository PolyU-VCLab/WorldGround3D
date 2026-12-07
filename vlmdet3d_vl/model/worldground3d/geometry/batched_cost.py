"""Batch the original focal/L1/GIoU/projected-center assignment costs."""

import torch
from torch.nn.utils.rnn import pad_sequence
from .box_coder import decode_center_offset_asinh
from .utils import box_cxcywh_to_xyxy, box_area


@torch.no_grad()
def batched_costs(matcher, outputs, cache):
    lengths = [0 if t is None else len(t["boxes"]) for t in cache]
    if not any(lengths):
        return [None] * len(cache)
    logits = outputs["pred_target_logits"].float()
    boxes = outputs["pred_box2d"].float()

    def padded(key, tail=()):
        rows = [
            logits.new_empty((0,) + tail) if t is None else t[key].float()
            for t in cache
        ]
        return pad_sequence(rows, batch_first=True)

    targets = padded("boxes", (4,))
    p = logits.sigmoid().clamp(1e-6, 1 - 1e-6)
    alpha, gamma = float(matcher.config.focal_alpha), float(matcher.config.focal_gamma)
    negative = -(1 - p).log() * (1 - alpha) * p.pow(gamma)
    positive = -p.log() * alpha * (1 - p).pow(gamma)
    score = (positive - negative)[..., None] * padded("valid_classification")[
        :, None, :
    ]
    valid2d = padded("valid_2d")[:, None, :]
    l1 = torch.cdist(boxes, targets, p=1) * valid2d
    a, b = box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(targets)
    lt = torch.maximum(a[:, :, None, :2], b[:, None, :, :2])
    rb = torch.minimum(a[:, :, None, 2:], b[:, None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(a)[:, :, None] + box_area(b)[:, None, :] - inter
    iou = inter / union.clamp_min(1e-7)
    lt = torch.minimum(a[:, :, None, :2], b[:, None, :, :2])
    rb = torch.maximum(a[:, :, None, 2:], b[:, None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    enclose = wh[..., 0] * wh[..., 1]
    giou = -(iou - (enclose - union) / enclose.clamp_min(1e-7)) * valid2d
    centers = outputs["pred_reference_points"].float() + decode_center_offset_asinh(
        outputs["pred_reg3d"].float()[..., :2],
        scale=matcher.box_coder.center_offset_asinh_scale,
        clamp=matcher.box_coder.center_offset_asinh_clamp,
    )
    center = (
        torch.cdist(centers, padded("projected_centers", (2,)), p=1)
        * padded("valid_3d")[:, None, :]
    )
    cost = (
        float(matcher.config.score_cost) * score
        + float(matcher.config.bbox_cost) * l1
        + float(matcher.config.giou_cost) * giou
        + float(matcher.config.center3d_cost) * center
    )
    cost = torch.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=-1e6)
    return [cost[i, :, :n] if n else None for i, n in enumerate(lengths)]
