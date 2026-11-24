"""Precision gate (spec §4.5a): side-path detection on random desktop poses.

Samples ≥100 random poses of the tagged dodecahedron (xy ±5 cm around the
scene home, random yaw, z at rest height / inradius), runs
render_side → pose_from_rgb, and writes outputs/pose_gate.json:

    {"p95_mm": float, "hit_rate": float, "n": int, "pass": bool}

pass = p95_mm <= 25.0 and hit_rate >= 0.90 and n >= 100.

Gate runs with the arm parked outside the overhead camera FOV (clear line of
sight); this measures tag geometric detectability per spec §4.5a (ruling
2026-11-24). Operational arm occlusion during grasp is measured separately as
eval hit-rate (spec §4.5). The park pose is ``ARM_PAN`` (shoulder_pan = +π/2).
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
from apriltag_pose import TAG_S_M, camera_K, pose_from_rgb, render_side  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "so101_mesh" / "dodeca_scene.xml"
FACES = ROOT / "assets" / "so101_mesh" / "dodeca_scene_faces.npz"
OUT_JSON = ROOT / "outputs" / "pose_gate.json"

SIDE_W, SIDE_H = 1600, 1200
# desk home of the dodeca in dodeca_scene.xml; ±5 cm box (spec §4.5)
CENTER_XY = (0.18, 0.06)
# park pose: arm outside overhead_cam FOV (clear line of sight) — gate measures
# tag geometric detectability, not grasp-time occlusion (spec §4.5a ruling)
ARM_PAN = math.pi / 2

P95_MAX_MM = 25.0
HIT_MIN = 0.90
N_MIN = 100


def _rot_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation taking unit vector a onto unit vector b (Rodrigues)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:
        if c > 0.0:
            return np.eye(3)
        return np.diag([1.0, -1.0, -1.0])
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
    )
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def _quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Rotation matrix → unit quaternion (w, x, y, z)."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
        y, z = (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def _load_scene() -> tuple[mujoco.MjModel, mujoco.MjData, int, int, int]:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dodeca")
    jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "dodeca_free")
    qa = int(model.jnt_qposadr[jnt])
    pan_adr = None
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if name == "shoulder_pan":
            pan_adr = int(model.jnt_qposadr[j])
            break
    if pan_adr is None:
        raise RuntimeError("shoulder_pan joint not found")
    return model, data, body, qa, pan_adr


def _sample_pose(
    rng: np.random.Generator, normals: np.ndarray, inradius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Random desktop pose: xy ±5 cm around home, random face down, random yaw."""
    x = CENTER_XY[0] + rng.uniform(-0.05, 0.05)
    y = CENTER_XY[1] + rng.uniform(-0.05, 0.05)
    z = inradius
    face_k = int(rng.integers(0, len(normals)))
    R0 = _rot_map(normals[face_k], np.array([0.0, 0.0, -1.0]))
    yaw = rng.uniform(-math.pi, math.pi)
    Rz = np.array(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return np.array([x, y, z]), _quat_wxyz(Rz @ R0)


def run_gate(n: int = 100, seed: int = 0) -> dict:
    """Run the detection chain on ``n`` random desktop poses; return gate dict."""
    if n < N_MIN:
        raise ValueError(f"gate requires n>={N_MIN}, got {n}")
    model, data, body, qa, pan_adr = _load_scene()
    data.qpos[pan_adr] = ARM_PAN

    faces = np.load(FACES)
    centres = faces["centres"]
    normals = faces["normals"]
    inradius = float(np.linalg.norm(centres, axis=1).mean())

    rng = np.random.default_rng(seed)
    errors_mm: list[float] = []
    hits = 0

    for _ in range(n):
        xyz, quat = _sample_pose(rng, normals, inradius)
        data.qpos[qa : qa + 3] = xyz
        data.qpos[qa + 3 : qa + 7] = quat
        mujoco.mj_forward(model, data)
        gt = data.xpos[body].copy()

        rgb = render_side(model, data, "overhead_cam", width=SIDE_W, height=SIDE_H)
        K = camera_K(model, "overhead_cam", SIDE_W, SIDE_H)
        pose = pose_from_rgb(rgb, K, FACES, TAG_S_M)
        if pose[3] != 1.0:
            continue
        hits += 1
        errors_mm.append(float(np.linalg.norm(pose[:3] - gt) * 1000.0))

    hit_rate = hits / float(n)
    if errors_mm:
        p95_mm = float(np.percentile(np.asarray(errors_mm), 95))
    else:
        # no detections at all: report a finite sentinel so the JSON stays
        # standards-compliant (json.dumps(inf) emits bare Infinity)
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
