"""Task 3: SmolVLA pose patch — unit tests (no VLM load).

`prepare_pose` / config / PEFT / `set_requires_grad` are exercised through
`SmolVLAPolicy.__new__` / `VLAFlowMatching.__new__` so no weights are built.
The real forward path lives in tests/test_pose_forward_smoke.py.
"""
import re

import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching

POSE_KEY = "observation.pose"


def _bare_policy(config: SmolVLAConfig | None = None) -> SmolVLAPolicy:
    """SmolVLAPolicy without __init__ (no VLM load); only .config attached."""
    policy = SmolVLAPolicy.__new__(SmolVLAPolicy)
    policy.config = config if config is not None else SmolVLAConfig()
    return policy


def _declare_pose(config: SmolVLAConfig) -> None:
    config.input_features[POSE_KEY] = PolicyFeature(type=FeatureType.STATE, shape=(10,))


def test_config_fields():
    """SmolVLAConfig defaults: pose_dim=4, max_pose_dim=8, train_pose_proj=True."""
    cfg = SmolVLAConfig()
    assert cfg.pose_dim == 10, f"pose_dim={cfg.pose_dim} != 10"
    assert cfg.max_pose_dim == 12, f"max_pose_dim={cfg.max_pose_dim} != 12"
    assert cfg.train_pose_proj is True, f"train_pose_proj={cfg.train_pose_proj!r} != True"


def test_prepare_pose_pads():
    """Declared pose in batch: raw 4-vector passed through, padded to (B, 8)."""
    cfg = SmolVLAConfig()
    _declare_pose(cfg)
    policy = _bare_policy(cfg)
    b = 3
    pose_in = torch.tensor(
        [[0.1, -0.2, 0.3, 1.0], [0.0, 0.0, 0.0, 0.0], [-0.5, 0.25, 0.02, 1.0]]
    )
    batch = {
        "observation.state": torch.rand(b, 6),
        POSE_KEY: pose_in,
    }
    out = policy.prepare_pose(batch)
    assert out.shape == (b, cfg.max_pose_dim), f"shape={tuple(out.shape)} != (3, 8)"
    assert torch.equal(out[:, :4], pose_in), "raw 4-vector not passed through"
    assert torch.all(out[:, 4:] == 0), "padding after dim 4 must be zeros"


def test_prepare_pose_missing_key_zeros():
    """Declared pose but batch lacks the key → zeros (visible=0), shape (B, 8)."""
    cfg = SmolVLAConfig()
    _declare_pose(cfg)
    policy = _bare_policy(cfg)
    b = 2
    batch = {"observation.state": torch.rand(b, 6)}
    out = policy.prepare_pose(batch)
    assert out.shape == (b, cfg.max_pose_dim), f"shape={tuple(out.shape)} != (2, 8)"
    assert torch.all(out == 0), "missing key must yield all-zero pose (visible=0)"
    assert torch.all(out[:, 7] == 0), "visible slot (idx 7) must be 0"


def test_prepare_pose_undeclared_none():
    """Config without observation.pose → prepare_pose returns None (baseline path)."""
    cfg = SmolVLAConfig()
    assert POSE_KEY not in cfg.input_features, "fresh config must not declare pose"
    policy = _bare_policy(cfg)
    out = policy.prepare_pose({"observation.state": torch.rand(1, 6)})
    assert out is None, f"undeclared pose must return None, got {type(out).__name__}"


def test_peft_regex_covers_pose():
    """PEFT default targets must match model.pose_proj.weight (and keep state_proj)."""
    policy = _bare_policy()
    pattern = policy._get_default_peft_targets()["target_modules"]
    assert re.search(pattern, "model.pose_proj.weight"), (
        f"PEFT target_modules regex does not match model.pose_proj.weight: {pattern}"
    )
    assert re.search(pattern, "model.state_proj.weight"), (
        f"PEFT target_modules regex lost state_proj coverage: {pattern}"
    )


def test_set_requires_grad_covers_pose():
    """set_requires_grad gates pose_proj on train_pose_proj like state_proj."""
    model = VLAFlowMatching.__new__(VLAFlowMatching)
    torch.nn.Module.__init__(model)  # allow submodule assignment without __init__
    model.config = SmolVLAConfig()
    model.state_proj = torch.nn.Linear(32, 8)
    model.pose_proj = torch.nn.Linear(8, 8)

    model.set_requires_grad()
    assert all(p.requires_grad for p in model.pose_proj.parameters()), (
        "train_pose_proj=True must leave pose_proj trainable"
    )

    model.config.train_pose_proj = False
    model.set_requires_grad()
    assert all(not p.requires_grad for p in model.pose_proj.parameters()), (
        "train_pose_proj=False must freeze pose_proj"
    )
    assert all(p.requires_grad for p in model.state_proj.parameters()), (
        "state_proj must stay trainable (train_state_proj untouched)"
    )
