"""Side-path AprilTag detection for the POOL top tags (scripts/apriltag_pose.py).

2026-11-26: scene has no dodecahedron — the estimator is tag_pose_from_rgb
for pool top tags (box=13, cyl=14, prism=15), returning the 8D TAG pose.
"""
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "so101_mesh" / "dodeca_scene.xml"

SIDE_W, SIDE_H = 1600, 1200
KNOWN_POS = (0.18, 0.06, 0.02)
KNOWN_YAW = 0.3
BOX_TAG_ID = 13


def _import_module():
    try:
        from scripts import apriltag_pose as ap
    except ImportError as exc:  # pragma: no cover
        pytest.fail(f"scripts.apriltag_pose not importable: {exc}")
    return ap


def _load_scene():
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "box_free")
    qa = int(m.jnt_qposadr[jnt])
    tag = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "box_tag")
    # park the arm at collect's stow home (raw qpos0 covers the pick band)
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "scripts"))
    from collect_dodeca_demos import _Sim
    sim = _Sim.__new__(_Sim)  # lightweight: only need q_home
    _Sim.__init__.__wrapped__ if False else None
    # full init is fine (scene load ~1 s) and guarantees identical q_home
    sim = _Sim()
    d.qpos[sim.qadr] = sim.q_home
    mujoco.mj_forward(m, d)
    return m, d, qa, tag


def _set_box(m, d, qa, xyz, yaw):
    d.qpos[qa : qa + 3] = xyz
    half = yaw / 2.0
    d.qpos[qa + 3 : qa + 7] = [np.cos(half), 0.0, 0.0, np.sin(half)]
    mujoco.mj_forward(m, d)


def test_known_pose_within_10mm():
    """Box top tag at a known pose: estimate within 10 mm, visible==1."""
    ap = _import_module()
    m, d, qa, tag = _load_scene()
    _set_box(m, d, qa, KNOWN_POS, KNOWN_YAW)
    gt = d.geom_xpos[tag].copy()

    rgb = ap.render_side(m, d, "overhead_cam", width=SIDE_W, height=SIDE_H)
    K = ap.camera_K(m, "overhead_cam", SIDE_W, SIDE_H)
    pose = ap.tag_pose_from_rgb(rgb, K, BOX_TAG_ID)

    assert pose.shape == (10,)
    assert pose[7] == 1.0, f"expected detection, got visible={pose[7]}"
    err_mm = float(np.linalg.norm(pose[:3] - gt) * 1000.0)
    assert err_mm < 10.0, f"err {err_mm:.2f} mm >= 10"


def test_render_shape_and_K():
    """render_side returns (1200,1600,3); camera_K fx matches fovy formula."""
    ap = _import_module()
    m, d, qa, tag = _load_scene()
    _set_box(m, d, qa, KNOWN_POS, KNOWN_YAW)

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
    """Box far outside the overhead view -> visible==0, pose all zero."""
    ap = _import_module()
    m, d, qa, tag = _load_scene()
    _set_box(m, d, qa, (2.0, 2.0, 0.03), 0.0)

    rgb = ap.render_side(m, d, "overhead_cam", width=SIDE_W, height=SIDE_H)
    K = ap.camera_K(m, "overhead_cam", SIDE_W, SIDE_H)
    pose = ap.tag_pose_from_rgb(rgb, K, BOX_TAG_ID)

    assert pose.shape == (10,)
    assert pose[7] == 0.0, f"expected no detection, got visible={pose[7]}"
    assert np.allclose(pose, 0.0)


def test_pool_tag_size_constant():
    ap = _import_module()
    assert ap.POOL_TAG_S_M == pytest.approx(0.022, rel=1e-12)
