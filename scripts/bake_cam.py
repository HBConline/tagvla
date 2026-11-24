"""Convert the silhouette-fit free-cam solution to a MuJoCo fixed-camera
pos/quat/fovy, verify at pose1 + home, and print the XML snippet.

Free-cam solution convention (Fitter.mask): camera position == (px, py, pz),
view direction = (cos el cos az, cos el sin az, sin el) at distance 1.
MuJoCo camera frame: -z = view dir, +y = up.

  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/bake_cam.py
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, "scripts")
from align_cam import (SCENE, JOINTS, set_pose, set_fovy)  # noqa: E402
from sil_match import real_mask, overlay, HIDE  # noqa: E402

OUT = Path("data/cam_align")
HOME = "2031,2068,2192,2102,2071,1838"
POSE1 = "2027,801,3033,2901,1962,1852"
# best ++-+ fit (sign convention: only id4/wrist_flex flipped)
X = (-0.799, -0.192, 1.002, 8.358, -46.004, 17.536)


def cam_quat(x):
    px, py, pz, az, el, _fovy = x
    f = np.array([math.cos(math.radians(el)) * math.cos(math.radians(az)),
                  math.cos(math.radians(el)) * math.sin(math.radians(az)),
                  math.sin(math.radians(el))])
    z = -f
    up = np.array([0.0, 0.0, 1.0])
    y = up - np.dot(up, z) * z
    y /= np.linalg.norm(y)
    xx = np.cross(y, z)
    R = np.stack([xx, y, z], axis=1)  # columns
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R.flatten()))
    return q, R


def red_area(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return int(((r > 120) & (r > 1.5 * g) & (r > 1.5 * b)).sum())


def main():
    q, _R = cam_quat(X)
    print(f'pos="{X[0]:.4f} {X[1]:.4f} {X[2]:.4f}" '
          f'quat="{q[0]:.4f} {q[1]:.4f} {q[2]:.4f} {q[3]:.4f}" '
          f'fovy="{X[5]:.2f}"')

    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=480, width=640)
    for tag, ticks, real_file in (("pose1", POSE1, "pose1_cam2.png"),
                                  ("home", HOME, "home_overhead.png")):
        set_pose(m, d, [int(t) for t in ticks.split(",")])
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [X[0] + math.cos(math.radians(X[4])) *
                         math.cos(math.radians(X[3])),
                         X[1] + math.cos(math.radians(X[4])) *
                         math.sin(math.radians(X[3])),
                         X[2] + math.sin(math.radians(X[4]))]
        cam.distance, cam.azimuth, cam.elevation = 1.0, X[3], X[4]
        r.update_scene(d, camera=cam)
        set_fovy(r._scene, X[5])
        sim = r.render()
        Image.fromarray(sim).save(OUT / f"bake_{tag}_sim.png")
        real = np.asarray(Image.open(OUT / real_file).convert("RGB"))
        sim_red, real_red = red_area(sim), red_area(real)
        ratio = math.sqrt(sim_red / max(real_red, 1))
        print(f"{tag}: cube red px sim={sim_red} real={real_red} "
              f"size ratio={ratio:.3f} (want 0.85-1.15)")
        # mask render: hide everything that is not arm/base
        for name in HIDE:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid >= 0:
                m.geom_rgba[gid, 3] = 0.0
        r.update_scene(d, camera=cam)
        set_fovy(r._scene, X[5])
        sim_m = r.render().max(2) > 30
        for name in HIDE:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid >= 0:
                m.geom_rgba[gid, 3] = 1.0
        box = (165, 0, 300, 470) if tag == "pose1" else (60, 0, 560, 480)
        real_m = real_mask(OUT / real_file, box,
                           keep_frac=0.3 if tag == "home" else 0.0)
        overlay(real_m, sim_m, OUT / f"bake_{tag}_overlay.png")
        # side-by-side for visual joint check
        both = Image.new("RGB", (1280, 480))
        both.paste(Image.open(OUT / real_file).convert("RGB"), (0, 0))
        both.paste(Image.fromarray(sim), (640, 0))
        both.save(OUT / f"bake_{tag}_sbs.png")
    r.close()
    print("done")


if __name__ == "__main__":
    main()
