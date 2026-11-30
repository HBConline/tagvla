"""Task 1: merged SO-101 + tagged-dodecahedron scene and physical feasibility.

Consumes the interfaces produced by scripts/merge_dodeca_scene.py:
  - assets/so101_mesh/dodeca_scene.xml
  - assets/so101_mesh/dodeca_scene_faces.npz
"""
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "so101_mesh" / "dodeca_scene.xml"
FACES = ROOT / "assets" / "so101_mesh" / "dodeca_scene_faces.npz"


def _model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(SCENE))


def test_scene_exists_and_loads():
    m = _model()
    for name in ("box", "cyl", "prism", "drop_box"):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) >= 0, name
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "dodeca") < 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam") >= 0


def test_graspable():
    # spec Q1 constants: opposite-face width (2.227 * edge) < gripper opening
    assert 2.227 * 0.022 < 0.055


def test_pool_meshes_and_tags():
    """Inline prism mesh exists; pool top tags are thin boxes on free bodies."""
    m = _model()
    prism = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, "prism")
    assert prism >= 0, "inline prism mesh missing"
    for tag in ("box_tag", "cyl_tag", "prism_tag"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, tag)
        assert gid >= 0, tag
        # thin box (planes are illegal on free bodies)
        assert m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX
        assert abs(float(m.geom_size[gid][2])) <= 0.001, m.geom_size[gid]
    # no legacy dodeca meshes
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, "dodeca_white") < 0


def test_camera_and_box():
    """2026-11-26 scene: only dodeca + open drop box; overhead cam z=0.45."""
    m = _model()
    cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
    assert m.cam_pos[cam][2] == 0.45
    bodies = {m.body(i).name for i in range(m.nbody)}
    assert "drop_box" in bodies
    for pool in ("box", "cyl", "prism"):
        assert pool in bodies
    # no dodeca any more (2026-11-26), clutter gone
    for gone in ("dodeca", "dodeca08", "dodeca11",
                 "red_cube", "banana", "apple", "cup"):
        assert gone not in bodies
    # no corner-tag geoms any more
    for i in range(m.ngeom):
        mat_id = m.geom_matid[i]
        if mat_id < 0:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id)
        assert not (name and name.startswith("corner")), name


def test_box_geometry():
    """Open box: 11 cm outer, 10 cm inner, 4 cm walls, tag plane on floor."""
    m = _model()
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "drop_box")
    assert bid >= 0
    np.testing.assert_allclose(m.body_pos[bid][:2], (0.16, -0.10), atol=1e-9)
    names = {}
    for i in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
        if n:
            names[n] = i
    for g in ("box_floor", "box_wall_n", "box_wall_s", "box_wall_e",
              "box_wall_w", "box_tag_floor"):
        assert g in names, g
    floor = names["box_floor"]
    # floor half-extents 0.055 -> 11 cm outer
    assert np.allclose(m.geom_size[floor][:2], 0.055, atol=1e-9)
    wall = names["box_wall_n"]
    # wall height half 0.02 -> 4 cm walls, rim top at 0.045
    assert np.isclose(m.geom_size[wall][2], 0.02, atol=1e-9)
    # tag pad present on the inner floor (thin BOX, not plane: plane UVs
    # mirror the pattern and the detector cannot decode it)
    tag = names["box_tag_floor"]
    assert m.geom_type[tag] == mujoco.mjtGeom.mjGEOM_BOX
    # and the texture is the id-12 tag
    mat_id = int(m.geom_matid[tag])
    mat = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id)
    assert mat == "box_tag_mat"


def test_no_clutter_geoms():
    m = _model()
    for i in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        for bad in ("red_cube", "banana", "apple", "cup", "axis_x",
                    "axis_y", "axis_z"):
            assert bad not in n, n


def test_faces_npz():
    data = np.load(FACES)
    centres, normals, us = data["centres"], data["normals"], data["us"]
    assert centres.shape == (12, 3)
    assert normals.shape == (12, 3)
    assert us.shape == (12, 3)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(us, axis=1), 1.0, atol=1e-6)
    # |centres| = inradius of the edge-0.022 dodecahedron (~0.0246 m)
    assert np.allclose(np.linalg.norm(centres, axis=1), 0.0246, atol=1e-3)
