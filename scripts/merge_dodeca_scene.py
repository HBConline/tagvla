"""Merge the tagged dodecahedron + corner AprilTag planes into the SO-101 scene.

Reads assets/so101_mesh/so101_scene.xml as text and injects:
  - body ``dodeca`` (white shell + black tag mesh geoms, freejoint, desk height)
  - four corner tag planes at (+-0.25, +-0.25) with materials corner0-3
  - overhead_cam lowered to z=0.45
Then copies mesh/texture assets and writes dodeca_scene_faces.npz (Task 2 input:
12 face centres/normals/us in metres, dodeca body frame).

External dependencies (not in this repo):
  - Source meshes/textures: D:/dodeca-apriltag/mujoco_scene/assets/
  - face_frames():          D:/dodeca-apriltag/dodeca_apriltag_model.py
                            (module imports build123d; installed in .venv)

Idempotent: outputs are always regenerated from the pristine base scene.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BASE_SCENE = REPO / "assets" / "so101_mesh" / "so101_scene.xml"
OUT_SCENE = REPO / "assets" / "so101_mesh" / "dodeca_scene.xml"
OUT_FACES = REPO / "assets" / "so101_mesh" / "dodeca_scene_faces.npz"
MESH_DST = REPO / "assets" / "so101_mesh"
TEX_DST = REPO / "assets" / "textures"
SRC_ASSETS = Path("D:/dodeca-apriltag/mujoco_scene/assets")

MESH_SCALE = 0.00055  # 40 mm model units -> 0.022 m edge
EDGE_MM = 40.0  # face_frames input, matches dodeca_apriltag_model.edge_a_mm
DODECA_POS = "0.18 0.06 0.03"  # free desk spot; settles onto a face under gravity
CORNER_POS = ((-0.25, -0.25), (0.25, -0.25), (0.25, 0.25), (-0.25, 0.25))

_ASSETS_XML = f"""    <mesh name="dodeca_white" file="dodeca_white.stl"
          scale="{MESH_SCALE} {MESH_SCALE} {MESH_SCALE}"/>
    <mesh name="dodeca_black" file="dodeca_black.stl"
          scale="{MESH_SCALE} {MESH_SCALE} {MESH_SCALE}"/>
    <material name="shell_white" rgba="0.95 0.95 0.95 1" specular="0" shininess="0"/>
    <material name="tag_black" rgba="0.01 0.01 0.01 1" specular="0" shininess="0"/>
"""
for _i in range(4):
    _ASSETS_XML += f"""    <texture name="corner{_i}" type="2d" file="../textures/corner_{_i}.png"/>
    <material name="corner{_i}" texture="corner{_i}" specular="0" shininess="0"/>
"""

_WORLD_XML = f"""    <!-- tagged dodecahedron: contype 1 / conaffinity 5 pairs with floor (1/1)
         and fingers (4/0) but NOT the arm chain (2/0), same as other objects -->
    <body name="dodeca" pos="{DODECA_POS}">
      <freejoint name="dodeca_free"/>
      <geom name="dodeca_shell" type="mesh" mesh="dodeca_white" material="shell_white"
            mass="0.03" friction="1.0 0.005 0.0001" contype="1" conaffinity="5"/>
      <geom name="dodeca_tags" type="mesh" mesh="dodeca_black" material="tag_black"
            mass="0" contype="0" conaffinity="0"/>
    </body>
    <!-- corner AprilTag planes, visual only, above the floor to avoid z-fighting -->
"""
for _i, (_x, _y) in enumerate(CORNER_POS):
    _WORLD_XML += (
        f'    <geom name="corner{_i}" type="plane" pos="{_x} {_y} 0.001" '
        f'size="0.07 0.07 0.01" material="corner{_i}" contype="0" conaffinity="0"/>\n'
    )


def _inject(base: str) -> str:
    """Return base scene text with assets, worldbody block, camera z patched."""
    if base.count("  </asset>") != 1:
        raise RuntimeError("expected exactly one </asset> in base scene")
    out = base.replace("  </asset>", _ASSETS_XML + "  </asset>")

    cam_re = re.compile(r'(<camera name="overhead_cam" pos="0 0 )0\.85(")')
    out, n = cam_re.subn(r"\g<1>0.45\g<2>", out)
    if n != 1:
        raise RuntimeError(f"expected one overhead_cam at z=0.85, patched {n}")

    marker = '    <camera name="overhead_cam"'
    if out.count(marker) != 1:
        raise RuntimeError("expected exactly one overhead_cam in worldbody")
    return out.replace(marker, _WORLD_XML + marker)


def _copy_assets() -> None:
    TEX_DST.mkdir(parents=True, exist_ok=True)
    for name in ("dodeca_white.stl", "dodeca_black.stl"):
        shutil.copy2(SRC_ASSETS / name, MESH_DST / name)
    for i in range(4):
        shutil.copy2(SRC_ASSETS / "textures" / f"corner_{i}.png", TEX_DST / f"corner_{i}.png")


def _write_faces() -> None:
    """face_frames(40) in mm; centres -> m via MESH_SCALE, axes stay unit."""
    sys.path.insert(0, str(SRC_ASSETS.parents[1]))  # D:/dodeca-apriltag
    import dodeca_apriltag_model

    frames = dodeca_apriltag_model.face_frames(EDGE_MM)
    if len(frames) != 12:
        raise RuntimeError(f"expected 12 faces, got {len(frames)}")
    centres = np.array([[v.X, v.Y, v.Z] for v, _, _ in frames]) * MESH_SCALE
    normals = np.array([[v.X, v.Y, v.Z] for _, v, _ in frames])
    us = np.array([[v.X, v.Y, v.Z] for _, _, v in frames])
    np.savez(OUT_FACES, centres=centres, normals=normals, us=us)


def main() -> None:
    _copy_assets()
    base = BASE_SCENE.read_text(encoding="utf-8")
    OUT_SCENE.write_text(_inject(base), encoding="utf-8")
    _write_faces()
    print(f"wrote {OUT_SCENE}")
    print(f"wrote {OUT_FACES}")
    for name in ("dodeca_white.stl", "dodeca_black.stl"):
        print(f"copied {MESH_DST / name}")
    for i in range(4):
        print(f"copied {TEX_DST / f'corner_{i}.png'}")


if __name__ == "__main__":
    main()
