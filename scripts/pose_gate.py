"""Precision gate (spec §4.5a): side-path detection on random pool poses.

2026-11-26: the scene has no dodecahedron any more — the gate samples
random desktop poses of the POOL BOX (top AprilTag id 13), runs
render_side → tag_pose_from_rgb, and writes outputs/pose_gate.json:

    {"p95_mm": float, "hit_rate": float, "n": int, "pass": bool}

pass = p95_mm <= 25.0 and hit_rate >= 0.90 and n >= 100.

Gate runs with the arm stowed (collect's pan=+1.5 park keeps the pick band
clear — verified 30/30 spawn detections); this measures tag geometric
detectability per spec §4.5a (ruling 2026-11-24). Operational arm occlusion
during grasp is measured separately as eval hit-rate (spec §4.5).
Thresholds are fixed by spec §4.5a — do not loosen them; fix the scene
(camera / tag size) instead.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

# allow `import apriltag_pose` whether run as script or loaded from tests
sys.path.insert(0, str(Path(__file__).resolve().parent))
from apriltag_pose import camera_K, render_side, tag_pose_from_rgb  # noqa: E402
from collect_dodeca_demos import (  # noqa: E402
    POOL_TAG_IDS,
    _Sim,
    _clear_of_box,
    _sample_desktop,
)

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "so101_mesh" / "dodeca_scene.xml"
FACES = ROOT / "assets" / "so101_mesh" / "dodeca_scene_faces.npz"
OUT_JSON = ROOT / "outputs" / "pose_gate.json"

SIDE_W, SIDE_H = 1600, 1200
# pick band centre (collect HOME_XY); ±5 cm (spec §4.5)
CENTER_XY = (0.18, 0.06)
# park pose: arm outside overhead_cam FOV (clear line of sight) — gate measures
# tag geometric detectability, not grasp-time occlusion (spec §4.5a ruling)
ARM_PAN = math.pi / 2

P95_MAX_MM = 25.0
HIT_MIN = 0.90
N_MIN = 100


def run_gate(n: int = 100, seed: int = 0) -> dict:
    """Run the detection chain on ``n`` random pool-box poses; gate dict."""
    if n < N_MIN:
        raise ValueError(f"gate requires n>={N_MIN}, got {n}")
    sim = _Sim()
    m, d = sim.model, sim.data
    # park arm as in collection (pan +1.5 keeps the pick band clear)
    d.qpos[:] = sim.qpos0
    d.qpos[sim.qadr] = sim.q_home
    mujoco.mj_forward(m, d)

    rng = np.random.default_rng(seed)
    tag_id = POOL_TAG_IDS["box"]
    errors_mm: list[float] = []
    hits = 0

    for _ in range(n):
        # random box pose in the pick band, random yaw, settled rest z
        sim.activate("box", box_half=(0.02, 0.02, 0.02))
        for _k in range(60):
            x = CENTER_XY[0] + rng.uniform(-0.05, 0.05)
            y = CENTER_XY[1] + rng.uniform(-0.05, 0.05)
            if _clear_of_box(x, y, *sim.box_xy) or _k == 59:
                break
        yaw = rng.uniform(-math.pi, math.pi)
        sim.place(x, y, yaw)
        d.qpos[sim.qadr] = sim.q_home
        mujoco.mj_forward(m, d)
        gt = d.geom_xpos[sim.tag_geom].copy()

        rgb = render_side(m, d, "overhead_cam", width=SIDE_W, height=SIDE_H)
        K = camera_K(m, "overhead_cam", SIDE_W, SIDE_H)
        pose = tag_pose_from_rgb(rgb, K, tag_id)
        if pose[7] != 1.0:
            continue
        hits += 1
        errors_mm.append(float(np.linalg.norm(pose[:3] - gt) * 1000.0))

    hit_rate = hits / float(n)
    if errors_mm:
        p95_mm = float(np.percentile(np.asarray(errors_mm), 95))
    else:
        p95_mm = 1e9
    passed = bool(
        p95_mm <= P95_MAX_MM and hit_rate >= HIT_MIN and n >= N_MIN
    )
    return {
        "p95_mm": p95_mm,
        "hit_rate": hit_rate,
        "n": int(n),
        "pass": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="AprilTag pose precision gate")
    parser.add_argument("--n", type=int, default=100, help="frames (>=100)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", type=Path, default=OUT_JSON, help="output json path"
    )
    args = parser.parse_args()

    result = run_gate(n=args.n, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"p95={result['p95_mm']:.2f} mm  hit={result['hit_rate']:.3f}  "
        f"n={result['n']}  pass={result['pass']}"
    )
    print(f"wrote {args.out}")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
