"""Task 2: side-path AprilTag detection module (scripts/apriltag_pose.py).

Consumes Task 1 interfaces:
  - assets/so101_mesh/dodeca_scene.xml
  - assets/so101_mesh/dodeca_scene_faces.npz
"""
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "so101_mesh" / "dodeca_scene.xml"
FACES = ROOT / "assets" / "so101_mesh" / "dodeca_scene_faces.npz"

SIDE_W, SIDE_H = 1600, 1200
KNOWN_POS = (0.03, -0.02, 0.02)
KNOWN_YAW = 0.3


def _import_module():
    try:
        from scripts import apriltag_pose as ap
    except ImportError as exc:  # pragma: no cover - RED path
        pytest.fail(f"scripts.apriltag_pose not importable: {exc}")
    return ap


def _load_scene():
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "dodeca")
    jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "dodeca_free")
    qa = int(m.jnt_qposadr[jnt])
    return m, d, body, qa


def _set_dodeca(m, d, qa, xyz, yaw):
    d.qpos[qa : qa + 3] = xyz
    half = yaw / 2.0
    d.qpos[qa + 3 : qa + 7] = [np.cos(half), 0.0, 0.0, np.sin(half)]
    mujoco.mj_forward(m, d)


def test_known_pose_within_10mm():
    """Single frame at known pose: estimate within 10 mm of GT, visible==1."""
    ap = _import_module()
    m, d, body, qa = _load_scene()
    _set_dodeca(m, d, qa, KNOWN_POS, KNOWN_YAW)
    gt = d.xpos[body].copy()

    rgb = ap.render_side(m, d, "overhead_cam", width=SIDE_W, height=SIDE_H)
    K = ap.camera_K(m, "overhead_cam", SIDE_W, SIDE_H)
    pose = ap.pose_from_rgb(rgb, K, FACES, ap.TAG_S_M)

    assert pose.shape == (4,)
    assert pose[3] == 1.0, f"expected detection, got visible={pose[3]}"
    err_mm = float(np.linalg.norm(pose[:3] - gt) * 1000.0)
    assert err_mm < 10.0, f"err {err_mm:.2f} mm >= 10"


def test_render_shape_and_K():
    """render_side returns (1200,1600,3); camera_K fx matches fovy formula."""
    ap = _import_module()
    m, d, body, qa = _load_scene()
    _set_dodeca(m, d, qa, KNOWN_POS, KNOWN_YAW)

    rgb = ap.render_side(m, d, "overhead_cam", width=SIDE_W, height=SIDE_H)
    assert isinstance(rgb, np.ndarray)
    assert rgb.shape == (SIDE_H, SIDE_W, 3)
    assert rgb.dtype == np.uint8

    K = ap.camera_K(m, "overhead_cam", SIDE_W, SIDE_H)
    assert K.shape == (3, 3)
    cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
    fovy_rad = np.deg2rad(float(m.cam_fovy[cam]))
    fx_expected = 0.5 * SIDE_H / np.tan(fovy_rad / 2.0)
    assert K[0, 0] == pytest.approx(fx_expected, rel=1e-12)
    assert K[0, 2] == SIDE_W / 2.0
    assert K[1, 2] == SIDE_H / 2.0


def test_missing_tag_visible_zero():
    """Dodeca moved far outside the overhead view → visible==0, xyz zero."""
    ap = _import_module()
    m, d, body, qa = _load_scene()
    # far outside fovy=70 at z=0.45 (half-width ~0.42 m)
    _set_dodeca(m, d, qa, (2.0, 2.0, 0.03), 0.0)

    rgb = ap.render_side(m, d, "overhead_cam", width=SIDE_W, height=SIDE_H)
    K = ap.camera_K(m, "overhead_cam", SIDE_W, SIDE_H)
    pose = ap.pose_from_rgb(rgb, K, FACES, ap.TAG_S_M)

    assert pose.shape == (4,)
    assert pose[3] == 0.0, f"expected no detection, got visible={pose[3]}"
    assert np.allclose(pose[:3], 0.0)


def test_tag_s_m_constant():
    """Module constant TAG_S_M = 39.4 * 0.00055 (spec §4.6 source)."""
    ap = _import_module()
    assert ap.TAG_S_M == pytest.approx(39.4 * 0.00055, rel=1e-15)
