"""Task 3 integration smoke: real smolvla_base forward with and without pose.

Loads `checkpoints/smolvla_base` locally (HF_HUB_OFFLINE=1), builds a random
batch (1x480x640 images, state (1,6), optional pose (1,10)) and runs
`policy.forward` on GPU (or CPU fallback):

  A. baseline config (pose undeclared)  -> loss finite, model.forward gets pose=None
  B. pose declared + pose in batch      -> loss finite, pose reaches model.forward as (1,8)
  C. pose declared, batch lacks key     -> loss finite, zeros flow through (visible=0)
  D. inference path                     -> predict_action_chunk passes pose to sample_actions

The spy assertions prove the pose actually traverses the call chain; a finite
loss alone would pass even if pose were silently dropped.
"""
import gc
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "smolvla_base"
POSE_KEY = "observation.pose"
TASK_TEXT = "pick up the red cube"


def _assert_finite_scalar(loss: torch.Tensor, label: str) -> None:
    assert isinstance(loss, torch.Tensor), f"{label}: expected Tensor loss, got {type(loss)}"
    assert loss.dim() == 0, f"{label}: expected scalar loss, got shape {tuple(loss.shape)}"
    assert torch.isfinite(loss), f"{label}: loss not finite: {loss}"


def _make_batch(policy, cfg, device, with_pose: bool) -> dict:
    batch = {}
    for key in cfg.image_features:
        batch[key] = torch.rand(1, 3, 480, 640, device=device)
    batch[OBS_STATE] = torch.rand(1, 6, device=device)
    batch["action"] = torch.rand(1, cfg.chunk_size, 6, device=device)

    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    enc = tokenizer(
        TASK_TEXT,
        max_length=cfg.tokenizer_max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    batch[OBS_LANGUAGE_TOKENS] = enc["input_ids"].to(device)
    batch[OBS_LANGUAGE_ATTENTION_MASK] = enc["attention_mask"].bool().to(device)

    if with_pose:
        # TagVLA-full raw pose: xyz + quat(wxyz) + vis + u,v  (10 dims)
        batch[POSE_KEY] = torch.tensor(
            [[0.10, -0.05, 0.02, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5]],
            device=device)
    return batch


def _install_spy(module, method_name: str, sink: dict) -> None:
    """Record kwargs passed to `module.<method_name>` without altering behavior."""
    orig = getattr(module, method_name)

    def spy(*args, **kwargs):
        sink.clear()
        sink.update(kwargs)
        return orig(*args, **kwargs)

    setattr(module, method_name, spy)


def test_forward_with_and_without_pose():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not CKPT.is_dir():
        pytest.skip(f"missing local checkpoint {CKPT} (CI has no weights)")

    cfg = SmolVLAConfig.from_pretrained(str(CKPT))
    cfg.device = device
    assert POSE_KEY not in cfg.input_features, (
        "baseline checkpoint must not declare observation.pose"
    )
    policy = SmolVLAPolicy.from_pretrained(str(CKPT), config=cfg)
    policy.to(device)
    policy.eval()

    forward_kwargs: dict = {}
    sample_kwargs: dict = {}
    try:
        _install_spy(policy.model, "forward", forward_kwargs)
        _install_spy(policy.model, "sample_actions", sample_kwargs)

        # --- A: baseline (pose undeclared) --------------------------------
        batch = _make_batch(policy, cfg, device, with_pose=False)
        loss, _ = policy.forward(dict(batch))
        _assert_finite_scalar(loss, "baseline forward")
        assert "pose" in forward_kwargs, "policy.forward must pass pose= to model.forward"
        assert forward_kwargs["pose"] is None, (
            f"undeclared pose must yield pose=None, got {type(forward_kwargs['pose']).__name__}"
        )

        # --- B: declared + pose in batch ----------------------------------
        cfg.input_features[POSE_KEY] = PolicyFeature(type=FeatureType.STATE, shape=(10,))
        batch_pose = _make_batch(policy, cfg, device, with_pose=True)
        loss, _ = policy.forward(dict(batch_pose))
        _assert_finite_scalar(loss, "forward with pose")
        pose = forward_kwargs.get("pose")
        assert pose is not None, "pose was not forwarded to model.forward"
        assert pose.shape == (1, cfg.max_pose_dim), (
            f"forwarded pose shape {tuple(pose.shape)} != (1, {cfg.max_pose_dim})"
        )
        assert torch.allclose(pose[:, :10], batch_pose[POSE_KEY]), (
            "raw pose 10-vector not passed through prepare_pose"
        )
        assert torch.all(pose[:, 10:] == 0), "pose padding must be zeros"

        # --- C: declared, batch lacks key -> zeros ------------------------
        loss, _ = policy.forward(dict(batch))
        _assert_finite_scalar(loss, "forward with missing pose key")
        pose = forward_kwargs.get("pose")
        assert pose is not None and torch.all(pose == 0), (
            "missing pose key must flow all-zero pose (visible=0)"
        )

        # --- D: inference path (predict_action_chunk -> sample_actions) ---
        actions = policy.predict_action_chunk(dict(batch_pose))
        assert actions.shape == (1, cfg.chunk_size, 6), (
            f"action chunk shape {tuple(actions.shape)} != (1, {cfg.chunk_size}, 6)"
        )
        assert torch.isfinite(actions).all(), "action chunk has non-finite values"
        pose = sample_kwargs.get("pose")
        assert pose is not None, "pose was not forwarded to model.sample_actions"
        assert pose.shape == (1, cfg.max_pose_dim), (
            f"inference pose shape {tuple(pose.shape)} != (1, {cfg.max_pose_dim})"
        )
    finally:
        del policy
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
