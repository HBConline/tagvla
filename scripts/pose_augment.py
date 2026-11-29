"""Read-side pose augmentation for the AprilTag-pose SmolVLA experiment (spec §5⚙).

`augment_pose` operates on RAW pose vectors in metres (the dataset's
``observation.pose`` column, `[x, y, z, (quat...), visible]`):

- xyz gets Gaussian noise with ``sigma_m`` (default 5 mm);
- with probability ``drop_p`` (default 0.25) the WHOLE vector is zeroed,
  including ``visible`` — the model's "no detection" convention.

The write side stays clean (Task 4 wrote ground-truth pose); augmentation is
applied only on the training read path. Wiring: `lerobot_train.py` wraps the
train dataset with :func:`wrap_train_dataset` when the policy config declares
``observation.pose`` — the baseline run (no declaration) never augments.

Augmented raw pose then flows through the preprocessor's MEAN_STD normalizer
(dataset stats), exactly like eval-time detector pose, so train and eval see
the same "dropped" distribution.
"""
from __future__ import annotations

import logging
from typing import Any

import torch
from torch.utils.data import Dataset

POSE_KEY = "observation.pose"


def augment_pose(
    pose: torch.Tensor,
    sigma_m: float = 0.005,
    drop_p: float = 0.25,
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Augment a clean pose tensor: xyz Gaussian noise + whole-vector drop.

    Args:
        pose: ``(..., D)`` raw pose; first 3 dims are xyz in metres.
        sigma_m: Gaussian noise sigma on xyz, in metres (default 5 mm).
        drop_p: probability of zeroing the ENTIRE vector (incl. visible).
        gen: optional ``torch.Generator`` for deterministic tests. Must be a
            CPU generator (tensors here are CPU); training leaves it ``None``
            so each dataloader worker uses its own seeded global RNG.

    Returns:
        A new tensor with the same shape/dtype as ``pose``; the input is not
        mutated. Dropped rows are exactly zero on all D dims.
    """
    dim = pose.shape[-1]
    if dim < 4:
        raise ValueError(f"expected pose last dim >= 4, got shape {tuple(pose.shape)}")
    if not pose.is_floating_point():
        raise TypeError(f"expected floating-point pose, got dtype {pose.dtype}")

    out = pose.clone()
    flat = out.reshape(-1, dim)

    # noise xyz only (quat/scale/visible stay clean; drop handles absence)
    noise = torch.randn(flat.shape[0], 3, device=flat.device, dtype=flat.dtype, generator=gen)
    flat[:, :3] += noise * sigma_m

    if drop_p > 0:
        drop = torch.rand(flat.shape[0], device=flat.device, dtype=flat.dtype, generator=gen) < drop_p
        flat[drop] = 0.0

    return flat.reshape(pose.shape)


class PoseAugmentDataset(Dataset):
    """Map-style wrapper applying :func:`augment_pose` to ``observation.pose``.

    Delegates every other attribute (``meta``, ``num_frames``, ``episodes``, …)
    to the wrapped dataset so ``lerobot_train``'s sampler / metrics / collate
    logic is untouched. Items without a pose key pass through unchanged.
    """

    def __init__(
        self,
        base: Any,
        sigma_m: float = 0.005,
        drop_p: float = 0.25,
        gen: torch.Generator | None = None,
    ) -> None:
        self.base = base
        self.sigma_m = sigma_m
        self.drop_p = drop_p
        self.gen = gen

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> Any:
        item = self.base[index]
        if isinstance(item, dict) and POSE_KEY in item:
            item[POSE_KEY] = augment_pose(
                item[POSE_KEY], sigma_m=self.sigma_m, drop_p=self.drop_p, gen=self.gen
            )
        return item

    def __getattr__(self, name: str) -> Any:
        # Only reached for attributes not found normally. Block dunder lookups
        # (unpickling/copy in spawn workers) so they cannot recurse before
        # `base` is set; delegate everything else, including private attrs
        # like `_is_finalized` that lerobot code may read.
        if name.startswith("__"):
            raise AttributeError(name)
        base = self.__dict__.get("base")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)


def wrap_train_dataset(
    dataset: Any, sigma_m: float = 0.005, drop_p: float = 0.25
) -> PoseAugmentDataset:
    """Wrap a train dataset with pose augmentation; logs once when attached."""
    logging.info(
        "Pose augmentation enabled on train dataset (sigma=%.1f mm, drop_p=%.2f)",
        sigma_m * 1000,
        drop_p,
    )
    return PoseAugmentDataset(dataset, sigma_m=sigma_m, drop_p=drop_p)
