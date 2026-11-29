"""Task 4: scripted dodecahedron pick demos -> LeRobot dataset with clean pose.

Consumes the interfaces produced by scripts/collect_dodeca_demos.py:
  - data/_pose_test/ (smoke output, gitignored under data/)
  - per-frame observation.pose = [x,y,z,qw,qx,qy,qz,visible,u,v] float32
    (spec §4.3 / §5: no noise on write; visible always 1 in these demos)
"""
import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "collect_dodeca_demos.py"
OUT = ROOT / "data" / "_pose_test"


def _load_module():
    if not SCRIPT.is_file():
        pytest.fail(f"missing {SCRIPT}")
    spec = importlib.util.spec_from_file_location("collect_dodeca_demos", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_smoke_dataset():
    """Smoke: 2 episodes -> loadable LeRobot dataset, pose is unnoised GT."""
    if OUT.exists():
        shutil.rmtree(OUT)

    mod = _load_module()
    assert hasattr(mod, "collect"), "collect_dodeca_demos.collect missing"

    gt = []  # float64 MuJoCo xpos per SAVED frame, same order as the dataset
    stats = mod.collect(out_dir=OUT, episodes=2, seed=0, gt_log=gt)
    assert stats["episodes"] >= 2, stats
    assert len(gt) >= 2

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id=stats["repo_id"], root=OUT)
    assert ds.meta.total_episodes >= 2, ds.meta.total_episodes
    assert len(ds) >= 2  # frames across episodes
    assert len(ds) == len(gt), (len(ds), len(gt))  # every frame has GT

    for i in (0, len(ds) - 1):
        row = ds.hf_dataset[i]
        pose = np.asarray(row["observation.pose"], dtype=np.float32)
        assert pose.shape == (10,), pose.shape
        assert pose[7] == 1.0, f"visible={pose[7]} (demos are always visible)"
        # clean GT: written float32 must match this frame's MuJoCo xpos < 1e-6
        dist = float(np.linalg.norm(pose[:3] - np.asarray(gt[i], dtype=np.float64)))
        assert dist < 1e-6, f"frame {i}: pose {pose[:3]} vs GT {gt[i]} dist={dist}"

    ds.finalize()
