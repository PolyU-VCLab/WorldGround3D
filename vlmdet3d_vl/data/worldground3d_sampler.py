# Copyright (c) WorldGround3D contributors. Licensed under Apache-2.0.

from __future__ import annotations

import math
from typing import Any, Iterator, Mapping, Sized

import torch
from torch.utils.data import Sampler

from .rgb_intrinsics_resize import (
    WORLDGROUND3D_RESIZE_FACTOR,
    WORLDGROUND3D_PIXEL_BUDGET,
)


class WorldGround3DBatchSampler(Sampler[list[Any]]):
    """Yield deterministic full batches and expose exact replay state.

    This intentionally is not ``torch.utils.data.BatchSampler``: InternEvo's
    checkpoint manager skips that generic wrapper because it has no replay
    contract. The training-state copy advances with completed batches while
    the dataloader copy may safely prefetch ahead.
    """

    def __init__(
        self,
        dataset: Sized,
        *,
        batch_size: int,
        num_replicas: int,
        rank: int,
        shuffle: bool = True,
        shuffle_block_size: int = 0,
        seed: int = 0,
        drop_last: bool = True,
        resize_scale_min: float = 1.0,
        resize_scale_max: float = 1.0,
        intrinsics_keep_prob: float = 1.0,
        augmentation_policy: str = "wilddet3d_square",
        pixel_budget: int = WORLDGROUND3D_PIXEL_BUDGET,
        aspect_ratio_min: float = 0.5,
        aspect_ratio_max: float = 2.0,
        size_factor: int = WORLDGROUND3D_RESIZE_FACTOR,
    ) -> None:
        if int(batch_size) <= 0:
            raise ValueError("WorldGround3D batch_size must be positive")
        if int(num_replicas) <= 0:
            raise ValueError("WorldGround3D num_replicas must be positive")
        if not 0 <= int(rank) < int(num_replicas):
            raise ValueError("WorldGround3D rank must be in [0, num_replicas)")
        if not drop_last:
            raise ValueError("WorldGround3DBatchSampler currently requires drop_last=True")
        if int(shuffle_block_size) < 0:
            raise ValueError("WorldGround3D shuffle_block_size must be non-negative")
        resize_scale_min = float(resize_scale_min)
        resize_scale_max = float(resize_scale_max)
        if (
            not math.isfinite(resize_scale_min)
            or not math.isfinite(resize_scale_max)
            or resize_scale_min <= 0.0
            or resize_scale_min > resize_scale_max
        ):
            raise ValueError(
                "WorldGround3D resize scale range must be finite, positive, and ordered"
            )
        intrinsics_keep_prob = float(intrinsics_keep_prob)
        if not math.isfinite(intrinsics_keep_prob) or not 0.0 <= intrinsics_keep_prob <= 1.0:
            raise ValueError("WorldGround3D intrinsics_keep_prob must be in [0,1]")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.shuffle_block_size = int(shuffle_block_size)
        self.seed = int(seed)
        self.resize_scale_min = resize_scale_min
        self.resize_scale_max = resize_scale_max
        self.intrinsics_keep_prob = intrinsics_keep_prob
        self.augmentation_policy = str(augmentation_policy).strip()
        if self.augmentation_policy != "wilddet3d_square":
            raise ValueError("Only wilddet3d_square preprocessing is supported")
        self.pixel_budget = int(pixel_budget)
        self.aspect_ratio_min = float(aspect_ratio_min)
        self.aspect_ratio_max = float(aspect_ratio_max)
        self.size_factor = int(size_factor)
        if self.pixel_budget <= 0 or self.size_factor <= 0:
            raise ValueError("pixel_budget and size_factor must be positive")
        if (
            not math.isfinite(self.aspect_ratio_min)
            or not math.isfinite(self.aspect_ratio_max)
            or self.aspect_ratio_min <= 0.0
            or self.aspect_ratio_min > self.aspect_ratio_max
        ):
            raise ValueError("aspect ratio range must be finite, positive, and ordered")
        self.drop_last = True
        self.epoch = 0
        self.batch_count = 0
        self.num_consumed_samples_in_epoch = 0
        if self.num_batches == 0:
            required = self.batch_size * self.num_replicas
            raise ValueError(
                "WorldGround3D dataset is too small for one distributed full batch: "
                f"len={len(self.dataset)}, required={required}"
            )

    @property
    def num_batches(self) -> int:
        return len(self.dataset) // (self.batch_size * self.num_replicas)

    @property
    def samples_per_rank(self) -> int:
        return self.num_batches * self.batch_size

    def _rank_indices(self) -> list[int]:
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            if self.shuffle_block_size <= 1:
                indices = torch.randperm(
                    len(self.dataset), generator=generator
                ).tolist()
            else:
                indices = self._block_shuffled_indices(generator)
        else:
            indices = list(range(len(self.dataset)))
        usable = self.samples_per_rank * self.num_replicas
        rank_indices = indices[:usable][self.rank:usable:self.num_replicas]
        if len(rank_indices) != self.samples_per_rank:
            raise RuntimeError("WorldGround3D distributed sampler produced uneven ranks")
        return rank_indices

    def _block_shuffled_indices(self, generator: torch.Generator) -> list[int]:
        """Shuffle contiguous blocks and then rows within every block."""
        dataset_size = len(self.dataset)
        block_size = self.shuffle_block_size
        num_blocks = (dataset_size + block_size - 1) // block_size
        block_order = torch.randperm(num_blocks, generator=generator).tolist()
        indices: list[int] = []
        for block_index in block_order:
            start = block_index * block_size
            stop = min(start + block_size, dataset_size)
            local_order = torch.randperm(stop - start, generator=generator)
            indices.extend((local_order + start).tolist())
        return indices

    def _batch_resize_scales(self) -> torch.Tensor:
        """Return one deterministic scale per global batch, shared by all ranks."""

        if self.resize_scale_min == self.resize_scale_max:
            return torch.full((self.num_batches,), self.resize_scale_min)
        generator = torch.Generator()
        # Keep augmentation randomness independent from index shuffling while
        # making resumed epochs reproduce the exact same scale sequence.
        generator.manual_seed(self.seed + self.epoch + 1_000_003)
        values = torch.rand(self.num_batches, generator=generator)
        return values.mul(self.resize_scale_max - self.resize_scale_min).add(
            self.resize_scale_min
        )

    def _intrinsics_keep_mask(self) -> torch.Tensor:
        """Return deterministic per-row calibration dropout decisions."""

        if self.intrinsics_keep_prob >= 1.0:
            return torch.ones(len(self.dataset), dtype=torch.bool)
        if self.intrinsics_keep_prob <= 0.0:
            return torch.zeros(len(self.dataset), dtype=torch.bool)
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch + 2_000_003)
        return torch.rand(len(self.dataset), generator=generator).lt(
            self.intrinsics_keep_prob
        )


    def _row_augmentation_parameters(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch + 4_000_003)
        crop_x = torch.rand(len(self.dataset), generator=generator)
        crop_y = torch.rand(len(self.dataset), generator=generator)
        seeds = torch.randint(
            0,
            2**31 - 1,
            (len(self.dataset),),
            generator=generator,
            dtype=torch.int64,
        )
        return crop_x, crop_y, seeds

    def _with_epoch(self, batch):
        if getattr(self.dataset, "uses_epoch_indices", False):
            return [dict(index=index, epoch=self.epoch) for index in batch]
        return batch

    def __iter__(self) -> Iterator[list[Any]]:
        indices = self._rank_indices()
        offset = int(self.num_consumed_samples_in_epoch)
        if offset < 0 or offset > len(indices) or offset % self.batch_size:
            raise RuntimeError(
                "invalid WorldGround3D sampler offset: "
                f"{offset} for {len(indices)} samples and batch {self.batch_size}"
            )
        resize_scales = self._batch_resize_scales()
        intrinsics_keep = self._intrinsics_keep_mask()
        row_augmentation = self._row_augmentation_parameters()
        while offset < len(indices):
            batch_index = offset // self.batch_size
            batch = indices[offset : offset + self.batch_size]
            if len(batch) != self.batch_size:
                raise RuntimeError("WorldGround3D sampler emitted an incomplete batch")
            offset += self.batch_size
            self.num_consumed_samples_in_epoch = offset
            self.batch_count += 1
            seeds = row_augmentation[2]
            yield self._with_epoch([(index, float(resize_scales[batch_index]), bool(intrinsics_keep[index]), int(seeds[index])) for index in batch])

    def __len__(self) -> int:
        return self.num_batches

    def set_epoch(self, epoch: int, consumed_samples: int = 0) -> None:
        consumed_samples = int(consumed_samples)
        if consumed_samples < 0 or consumed_samples > self.samples_per_rank:
            raise ValueError("WorldGround3D consumed_samples is outside the epoch")
        if consumed_samples % self.batch_size:
            raise ValueError("WorldGround3D consumed_samples must align to a full batch")
        self.epoch = int(epoch)
        self.num_consumed_samples_in_epoch = consumed_samples
        self.batch_count = consumed_samples // self.batch_size

    def state_dict(self) -> dict[str, Any]:
        state = {
            "format": "qwen35-worldground3d-batch-sampler",
            "dataset_size": len(self.dataset),
            "batch_size": self.batch_size,
            "num_replicas": self.num_replicas,
            "shuffle": self.shuffle,
            "shuffle_block_size": self.shuffle_block_size,
            "seed": self.seed,
            "resize_scale_min": self.resize_scale_min,
            "resize_scale_max": self.resize_scale_max,
            "intrinsics_keep_prob": self.intrinsics_keep_prob,
            "augmentation_policy": self.augmentation_policy,
            "pixel_budget": self.pixel_budget,
            "aspect_ratio_min": self.aspect_ratio_min,
            "aspect_ratio_max": self.aspect_ratio_max,
            "size_factor": self.size_factor,
            "epoch": self.epoch,
            "batch_count": self.batch_count,
            "num_consumed_samples_in_epoch": self.num_consumed_samples_in_epoch,
        }
        if hasattr(self.dataset, 'recipe_identity'):
            state['recipe_identity'] = self.dataset.recipe_identity
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        state_format = state.get("format")
        expected = {
            "format": state_format,
            "dataset_size": len(self.dataset),
            "batch_size": self.batch_size,
            "num_replicas": self.num_replicas,
            "shuffle": self.shuffle,
            "shuffle_block_size": self.shuffle_block_size,
            "seed": self.seed,
            "resize_scale_min": self.resize_scale_min,
            "resize_scale_max": self.resize_scale_max,
            "intrinsics_keep_prob": self.intrinsics_keep_prob,
        }
        if hasattr(self.dataset, 'recipe_identity'):
            expected['recipe_identity'] = self.dataset.recipe_identity
        if state_format != "qwen35-worldground3d-batch-sampler":
            raise ValueError(
                f"unsupported WorldGround3D sampler checkpoint format: {state_format!r}"
            )
        expected.update(
            augmentation_policy=self.augmentation_policy,
            pixel_budget=self.pixel_budget,
            aspect_ratio_min=self.aspect_ratio_min,
            aspect_ratio_max=self.aspect_ratio_max,
            size_factor=self.size_factor,
        )
        mismatches = {
            key: (expected_value, state.get(key))
            for key, expected_value in expected.items()
            if state.get(key) != expected_value
        }
        if mismatches:
            raise ValueError(
                f"WorldGround3D sampler checkpoint is incompatible: {mismatches}"
            )
        self.set_epoch(
            int(state["epoch"]),
            consumed_samples=int(state["num_consumed_samples_in_epoch"]),
        )
        if int(state["batch_count"]) != self.batch_count:
            raise ValueError(
                "WorldGround3D sampler checkpoint batch_count does not match its offset"
            )

    def copy(self) -> "WorldGround3DBatchSampler":
        copied = type(self)(
            self.dataset,
            batch_size=self.batch_size,
            num_replicas=self.num_replicas,
            rank=self.rank,
            shuffle=self.shuffle,
            shuffle_block_size=self.shuffle_block_size,
            seed=self.seed,
            drop_last=self.drop_last,
            resize_scale_min=self.resize_scale_min,
            resize_scale_max=self.resize_scale_max,
            intrinsics_keep_prob=self.intrinsics_keep_prob,
            augmentation_policy=self.augmentation_policy,
            pixel_budget=self.pixel_budget,
            aspect_ratio_min=self.aspect_ratio_min,
            aspect_ratio_max=self.aspect_ratio_max,
            size_factor=self.size_factor,
        )
        copied.load_state_dict(self.state_dict())
        return copied


__all__ = ["WorldGround3DBatchSampler"]
