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
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "dodeca") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam") >= 0
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam") >= 0


def test_graspable():
    # spec Q1 constants: opposite-face width (2.227 * edge) < gripper opening
    assert 2.227 * 0.022 < 0.055


def test_mesh_scale():
    m = _model()
    mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, "dodeca_white")
    assert mid >= 0
    assert np.allclose(m.mesh_scale[mid], 0.00055, rtol=1e-6)
    # white mesh geom must exist and reference that mesh
    white_geoms = [
        g for g in range(m.ngeom)
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_dataid[g] == mid
    ]
    assert len(white_geoms) >= 1
    # vertex-to-vertex span of the geom's mesh (= 2 x circumradius
    # = 2 x 1.401 x edge, in [0.060, 0.063] m)
    adr, num = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    verts = m.mesh_vert[adr:adr + num]
    span = 2.0 * float(np.linalg.norm(verts, axis=1).max())
    assert 0.060 <= span <= 0.063, span


def test_camera_and_corners():
    m = _model()
    cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
    assert m.cam_pos[cam][2] == 0.45
    # four corner tag planes at (+-0.25, +-0.25)
    xys = set()
    for i in range(m.ngeom):
        mat_id = m.geom_matid[i]
        if mat_id < 0:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id)
        if name and name.startswith("corner"):
            x, y = m.geom_pos[i][0], m.geom_pos[i][1]
            xys.add((round(float(x), 3), round(float(y), 3)))
            # plane size[0:1] are half-extents: 0.03 -> full side 0.06 m (spec §4.6)
            assert np.allclose(m.geom_size[i][:2], 0.03, atol=1e-9), m.geom_size[i]
    assert xys == {(0.25, 0.25), (0.25, -0.25), (-0.25, 0.25), (-0.25, -0.25)}


def test_corner_tag_side():
    # spec §4.6: corner tag full side is 0.06 m
    m = _model()
    sides = []
    for i in range(m.ngeom):
        mat_id = m.geom_matid[i]
        if mat_id < 0:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id)
        if name and name.startswith("corner"):
            sides.append(2.0 * float(m.geom_size[i][0]))
    assert len(sides) == 4
    assert np.allclose(sides, 0.06, atol=1e-9), sides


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
