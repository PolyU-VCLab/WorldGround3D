"""Narrow FLA kernel workaround for the validated SM100 training image."""
from __future__ import annotations

import logging
import os

import torch


def configure_blackwell_chunk_o() -> None:
    """Avoid the chunk-o autotune candidate observed hanging on B200.

    Selecting one existing candidate also bypasses autotune cache selection.
    Keep this isolated from FLA's other kernels and from NCCL algorithms.
    """
    if os.environ.get("WORLDGROUND3D_FLA_SAFE_CHUNK_O", "0") != "1":
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        return
    from fla.ops.common.chunk_o import chunk_fwd_kernel_o

    tuner = chunk_fwd_kernel_o
    while not hasattr(tuner, "configs") and hasattr(tuner, "fn"):
        tuner = tuner.fn
    candidates = getattr(tuner, "configs", ())
    selected = [c for c in candidates if c.kwargs.get("BK") == 128
                and c.kwargs.get("BV") == 128 and c.num_warps == 8 and c.num_stages == 3]
    if len(selected) != 1:
        raise RuntimeError("FLA chunk-o workaround requires the validated BK=BV=128, warps=8, stages=3 candidate")
    tuner.configs = selected
    tuner.cache.clear()
    logging.getLogger(__name__).warning(
        "SM100 FLA chunk_fwd_kernel_o: fixed BK=BV=128, warps=8, stages=3; other kernels unchanged"
    )
