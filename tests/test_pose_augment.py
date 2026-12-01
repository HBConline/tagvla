"""Task 5: pose read-side augmentation stats + baseline not wired.

Brief Step 1 `test_pose_augmentation`: one clean pose batch (4096x4) run 10
times through `augment_pose` -> xyz jitter displacement mean in [3,7] mm
(target sigma=5mm) and visible==0 drop rate in [0.15,0.35] (target p=0.25);
baseline config must not carry the augmentation step.
"""
from pathlib import Path

import torch
import yaml

from scripts.pose_augment import augment_pose

ROOT = Path(__file__).resolve().parents[1]
BASELINE_YAML = ROOT / "configs" / "dodeca_sim_baseline.yaml"
POSE_YAML = ROOT / "configs" / "dodeca_sim_pose.yaml"

CLEAN_XYZ = torch.tensor([0.15, -0.05, 0.02])  # a plausible desktop pose in metres
BATCH = 4096
RUNS = 10


def _clean_batch() -> torch.Tensor:
    pose = torch.zeros(BATCH, 4)
    pose[:, :3] = CLEAN_XYZ
    pose[:, 3] = 1.0
    return pose


def test_pose_augmentation():
    gen = torch.Generator().manual_seed(0)
    clean = _clean_batch()

    total = 0
    dropped = 0
    disp_sum_m = 0.0
    disp_n = 0
    for _ in range(RUNS):
        out = augment_pose(clean.clone(), gen=gen)
        assert out.shape == clean.shape
        visible = out[:, 3] == 0
        dropped += int(visible.sum())
        total += BATCH

        # Displacement of jittered (kept) samples: E[|N(0,sigma)|] per axis
        # = sigma*sqrt(2/pi) ~= 0.798*sigma ~= 4.0 mm for sigma=5mm -> inside [3,7].
        kept = ~visible
        disp = (out[kept, :3] - clean[kept, :3]).abs()
        disp_sum_m += float(disp.mean())
        disp_n += 1

        # Dropped rows must be zeroed end-to-end (xyz AND visible), spec: visible=0, xyz=0.
        if visible.any():
            assert torch.all(out[visible] == 0), "dropped pose rows must be fully zeroed"

    mean_disp_mm = disp_sum_m / disp_n * 1000
    drop_rate = dropped / total
    assert 3.0 <= mean_disp_mm <= 7.0, f"xyz jitter mean displacement {mean_disp_mm:.3f} mm not in [3,7]"
    assert 0.15 <= drop_rate <= 0.35, f"visible==0 rate {drop_rate:.4f} not in [0.15,0.35]"

    # Kept samples keep visible==1 (only whole-vector zeroing drops, never partial).
    out = augment_pose(clean.clone(), gen=gen)
    kept_mask = out[:, 3] != 0
    assert torch.all(out[kept_mask, 3] == 1.0)


def test_augment_deterministic_with_gen():
    clean = _clean_batch()
    a = augment_pose(clean.clone(), gen=torch.Generator().manual_seed(7))
    b = augment_pose(clean.clone(), gen=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)

    c = augment_pose(clean.clone(), gen=torch.Generator().manual_seed(8))
    assert not torch.equal(a, c)


def test_baseline_yaml_has_no_augmentation():
    """Baseline config must not wire the augmentation (brief: yaml/processor 无该步).

    The pose feature declaration IS the augmentation switch: lerobot_train's
    loading-path hook only fires when `observation.pose` is in the resolved
    policy config's input_features, so a baseline yaml without the feature can
    never attach the augmentation step.
    """
    baseline = yaml.safe_load(BASELINE_YAML.read_text(encoding="utf-8"))
    pose = yaml.safe_load(POSE_YAML.read_text(encoding="utf-8"))

    assert "input_features" not in baseline.get("policy", {}), baseline["policy"]
    assert "observation.pose" in str(pose["policy"]["input_features"])
