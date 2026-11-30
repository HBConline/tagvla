"""Merge the tagged object POOL + open box into the SO-101 scene.

2026-11-26 user ruling (generalisation push):
  - NO dodecahedron in the scene any more
  - pool of graspable tagged objects (one active per episode, rest off-view):
      box   — cube/brick, random aspect + size, top AprilTag id 13
      cyl   — cylinder, random radius/height, top AprilTag id 14
      prism — equilateral triangular prism (inline mesh), top tag id 15
  - colours are mutated per episode by collect (red/yellow/blue/green/…)
  - static open-top drop box with AprilTag id 12 on the inner floor
  - language-varied task text lives in collect (TASK templates)

Detection contract: every pool object carries a TOP tag of the same
physical size (half-extent 0.011 m -> full 0.022 m, black border 0.8x);
the pose observation is the TAG pose (train GT and eval PnP are the
same quantity — no size-dependent centre recovery).

Idempotent: outputs are always regenerated from the pristine base scene.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BASE_SCENE = REPO / "assets" / "so101_mesh" / "so101_scene.xml"
OUT_SCENE = REPO / "assets" / "so101_mesh" / "dodeca_scene.xml"
OUT_FACES = REPO / "assets" / "so101_mesh" / "dodeca_scene_faces.npz"
TEX_DST = REPO / "assets" / "textures"
SRC_ASSETS = Path("D:/dodeca-apriltag/mujoco_scene/assets")

# drop box geometry (matches collect BOX_* constants)
BOX_XY = (0.16, -0.10)
BOX_OUTER_HALF = 0.055
BOX_INNER_HALF = 0.05
BOX_WALL_T = 0.005
BOX_WALL_H = 0.04
BOX_FLOOR_T = 0.005
BOX_TAG_ID = 12
BOX_TAG_HALF = 0.04

# top-tag physical size shared by every pool object (collect + detection)
POOL_TAG_HALF = 0.011  # full 0.022 m, black border 0.8 * 0.022

# bodies/geoms deleted from the base scene
_DELETE_BODIES = ("red_cube", "banana", "apple", "cup")
_DELETE_GEOMS = ("axis_x", "axis_y", "axis_z")

# equilateral triangular prism: side a, height h, centred at origin
PRISM_A = 0.055
PRISM_H = 0.030
_R = PRISM_A / np.sqrt(3.0)  # circumradius
_PRISM_PTS = [
    (0.0, _R, PRISM_H / 2),
    (-PRISM_A / 2, -_R / 2, PRISM_H / 2),
    (PRISM_A / 2, -_R / 2, PRISM_H / 2),
    (0.0, _R, -PRISM_H / 2),
    (-PRISM_A / 2, -_R / 2, -PRISM_H / 2),
    (PRISM_A / 2, -_R / 2, -PRISM_H / 2),
]
# bottom tri (3,4,5), top tri (0,1,2), three quad sides as triangle pairs
_PRISM_FACES = [
    3, 5, 4, 0, 1, 2,
    0, 3, 4, 0, 4, 1,
    1, 4, 5, 1, 5, 2,
    2, 5, 3, 2, 3, 0,
]
_PRISM_V = " ".join(f"{c:.5f}" for p in _PRISM_PTS for c in p)
_PRISM_F = " ".join(str(i) for i in _PRISM_FACES)

_ASSETS_XML = f"""    <material name="pool_white" rgba="0.94 0.94 0.96 1" specular="0" shininess="0"/>
    <material name="box_body_mat" rgba="0.75 0.78 0.82 1" specular="0" shininess="0"/>
    <mesh name="prism" vertex="{_PRISM_V}" face="{_PRISM_F}"/>
    <texture name="box_tag" type="2d" file="../textures/box_tag.png"/>
    <material name="box_tag_mat" texture="box_tag" specular="0" shininess="0"/>
    <texture name="cube_tag" type="2d" file="../textures/cube_tag.png"/>
    <material name="cube_tag_mat" texture="cube_tag" specular="0" shininess="0"/>
    <texture name="cyl_tag" type="2d" file="../textures/cyl_tag.png"/>
    <material name="cyl_tag_mat" texture="cyl_tag" specular="0" shininess="0"/>
    <texture name="prism_tag" type="2d" file="../textures/prism_tag.png"/>
    <material name="prism_tag_mat" texture="prism_tag" specular="0" shininess="0"/>
"""

_STASH = {
    "box": (1.45, 1.45),
    "cyl": (1.20, 1.20),
    "prism": (1.30, 1.45),
}

_POOL_BODIES = f"""    <!-- pool box (cube/brick): size + colour mutated per episode; tag id 13 -->
    <body name="box" pos="{_STASH['box'][0]} {_STASH['box'][1]} 0.05">
      <freejoint name="box_free"/>
      <geom name="box_body" type="box" size="0.02 0.02 0.02"
            material="pool_white" mass="0.05"
            friction="1.0 0.005 0.0001" contype="1" conaffinity="5"/>
      <geom name="box_tag" type="box" size="{POOL_TAG_HALF} {POOL_TAG_HALF} 0.0002"
            pos="0 0 0.0202" material="cube_tag_mat"
            contype="0" conaffinity="0"/>
    </body>
    <!-- pool cylinder: r/h mutated per episode; tag id 14 -->
    <body name="cyl" pos="{_STASH['cyl'][0]} {_STASH['cyl'][1]} 0.05">
      <freejoint name="cyl_free"/>
      <geom name="cyl_body" type="cylinder" size="0.02 0.02"
            material="pool_white" mass="0.05"
            friction="1.0 0.005 0.0001" contype="1" conaffinity="5"/>
      <geom name="cyl_tag" type="box" size="{POOL_TAG_HALF} {POOL_TAG_HALF} 0.0002"
            pos="0 0 0.0202" material="cyl_tag_mat"
            contype="0" conaffinity="0"/>
    </body>
    <!-- pool triangular prism (fixed size, inline mesh); tag id 15 -->
    <body name="prism" pos="{_STASH['prism'][0]} {_STASH['prism'][1]} 0.05">
      <freejoint name="prism_free"/>
      <geom name="prism_body" type="mesh" mesh="prism"
            material="pool_white" mass="0.05"
            friction="1.0 0.005 0.0001" contype="1" conaffinity="5"/>
      <geom name="prism_tag" type="box" size="{POOL_TAG_HALF} {POOL_TAG_HALF} 0.0002"
            pos="0 0 {PRISM_H / 2 + 0.0002:.4f}" material="prism_tag_mat"
            contype="0" conaffinity="0"/>
    </body>
"""

_BX, _BY = BOX_XY
_oh, _it, _wh, _ft = BOX_OUTER_HALF, BOX_WALL_T, BOX_WALL_H, BOX_FLOOR_T
_WALL_Z = BOX_FLOOR_T + BOX_WALL_H / 2
_WALL_Y = _oh - _it / 2
_WORLD_XML = f"""    <!-- POOL: one object active per episode (collect rebinds + stashes) -->
{_POOL_BODIES}
    <!-- open-top drop box: static, AprilTag id{BOX_TAG_ID} on the inner floor -->
    <body name="drop_box" pos="{_BX} {_BY} 0">
      <geom name="box_floor" type="box" size="{_oh} {_oh} {_ft / 2}"
            pos="0 0 {_ft / 2}" material="box_body_mat"
            friction="1.2 0.005 0.0001" contype="1" conaffinity="5"/>
      <geom name="box_wall_n" type="box" size="{_oh} {_it / 2} {_wh / 2}"
            pos="0 {_WALL_Y} {_WALL_Z}" material="box_body_mat"
            contype="1" conaffinity="5"/>
      <geom name="box_wall_s" type="box" size="{_oh} {_it / 2} {_wh / 2}"
            pos="0 {-_WALL_Y} {_WALL_Z}" material="box_body_mat"
            contype="1" conaffinity="5"/>
      <geom name="box_wall_e" type="box" size="{_it / 2} {BOX_INNER_HALF} {_wh / 2}"
            pos="{_WALL_Y} 0 {_WALL_Z}" material="box_body_mat"
            contype="1" conaffinity="5"/>
      <geom name="box_wall_w" type="box" size="{_it / 2} {BOX_INNER_HALF} {_wh / 2}"
            pos="{-_WALL_Y} 0 {_WALL_Z}" material="box_body_mat"
            contype="1" conaffinity="5"/>
      <geom name="box_tag_floor" type="box" size="{BOX_TAG_HALF} {BOX_TAG_HALF} 0.0001"
            pos="0 0 {_ft + 0.0003}" material="box_tag_mat"
            contype="0" conaffinity="0"/>
    </body>
"""


def _delete_blocks(text: str, tag: str, name: str) -> str:
    pat = re.compile(
        rf'[ \t]*<{tag} name="{re.escape(name)}"[^>]*>.*?</{tag}>\n',
        re.S,
    )
    out, n = pat.subn("", text, count=1)
    if n != 1:
        raise RuntimeError(f"expected one <{tag} name={name}>, removed {n}")
    return out


def _delete_geom(text: str, name: str) -> str:
    pat = re.compile(rf'[ \t]*<geom name="{re.escape(name)}".*?/>\n', re.S)
    out, n = pat.subn("", text, count=1)
    if n != 1:
        raise RuntimeError(f"expected one geom {name}, removed {n}")
    return out


def _inject(base: str) -> str:
    if base.count("  </asset>") != 1:
        raise RuntimeError("expected exactly one </asset> in base scene")
    out = base.replace("  </asset>", _ASSETS_XML + "  </asset>")

    for name in _DELETE_BODIES:
        out = _delete_blocks(out, "body", name)
    for name in _DELETE_GEOMS:
        out = _delete_geom(out, name)

    cam_re = re.compile(r'(<camera name="overhead_cam" pos="0 0 )0\.85(")')
    out, n = cam_re.subn(r"\g<1>0.45\g<2>", out)
    if n != 1:
        raise RuntimeError(f"expected one overhead_cam at z=0.85, patched {n}")

    wrist_re = re.compile(
        r'<camera name="wrist_cam" pos="0\.03 0 0\.035" '
        r'quat="0\.6361 -0\.3460 0\.3296 -0\.6058"')
    out, n = wrist_re.subn(
        '<camera name="wrist_cam" pos="0 -0.06 0.02" '
        'quat="0.060594 -0.007627 -0.124604 0.990325"', out)
    if n != 1:
        raise RuntimeError(f"expected one stock wrist_cam, patched {n}")

    marker = '    <camera name="overhead_cam"'
    if out.count(marker) != 1:
        raise RuntimeError("expected exactly one overhead_cam in worldbody")
    return out.replace(marker, _WORLD_XML + marker)


def _write_tag_textures() -> None:
    gen_dir = Path("D:/dodeca-apriltag/mujoco_scene")
    sys.path.insert(0, str(gen_dir))
    import gen_assets  # guarded main; helpers only

    codes = gen_assets.load_codes(16)  # ids up to 15
    TEX_DST.mkdir(parents=True, exist_ok=True)
    gen_assets.make_tag_png(codes[BOX_TAG_ID], TEX_DST / "box_tag.png", px=512)
    gen_assets.make_tag_png(codes[13], TEX_DST / "cube_tag.png", px=512)
    gen_assets.make_tag_png(codes[14], TEX_DST / "cyl_tag.png", px=512)
    gen_assets.make_tag_png(codes[15], TEX_DST / "prism_tag.png", px=512)


def _write_faces() -> None:
    """Legacy face-frame npz (kept for old analysis scripts/tests)."""
    sys.path.insert(0, str(SRC_ASSETS.parents[1]))
    import dodeca_apriltag_model

    frames = dodeca_apriltag_model.face_frames(40.0)
    if len(frames) != 12:
        raise RuntimeError(f"expected 12 faces, got {len(frames)}")
    centres = np.array([[v.X, v.Y, v.Z] for v, _, _ in frames]) * 0.00055
    normals = np.array([[v.X, v.Y, v.Z] for _, v, _ in frames])
    us = np.array([[v.X, v.Y, v.Z] for _, _, v in frames])
    np.savez(OUT_FACES, centres=centres, normals=normals, us=us)


def main() -> None:
    _write_tag_textures()
    base = BASE_SCENE.read_text(encoding="utf-8")
    OUT_SCENE.write_text(_inject(base), encoding="utf-8")
    _write_faces()
    print(f"wrote {OUT_SCENE}")
    print("wrote 4 tag textures (ids 12/13/14/15)")


if __name__ == "__main__":
    main()
