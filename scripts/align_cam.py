"""Render sim cameras at a known real-arm pose for camera alignment (plan stage 0).

Set the pose from real REG_PRESENT_POS read-back ticks, render both camera
views offscreen to data/cam_align/fit_*.png, compare against real captures
(home_overhead.png / home_wrist.png), edit the specs below, repeat. Final
values get baked back into so101_scene.xml as pos/quat/fovy.

Uses mjv FREE cameras (lookat/azimuth/elevation/distance) because MuJoCo
3.17's offscreen pipeline IGNORES model.cam_pos/cam_quat overrides for
FIXED cameras (verified: a fixed cam aimed at empty floor still renders the
XML pose). Model cameras still work when loaded from XML, so baking back is
safe. Conventions (measured):
    cam pos = lookat - d*cos(el)*(cos az, sin az, 0) - d*sin(el)*(0,0,1)
    elevation < 0 = camera above, looking down. azimuth 0 = camera at -x.

  python scripts/align_cam.py [--ticks 2031,2068,2192,2102,2071,1838]
"""
import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

SCENE = "assets/so101_mesh/so101_scene.xml"
OUT = Path("data/cam_align")
RAD_PER_TICK = 2 * math.pi / 4096
ASPECT = 640 / 480

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"]
GRIPPER_CLOSED, GRIPPER_OPEN = 2057, 3477  # two-point calib 2026-11-03 (COM3)
GRIPPER_RANGE = 1.74533  # sim joint range, 0 = closed

# per-servo sign/offset, single source of truth. Verified by the 16-combo sign
# grid at pose1 (data/cam_align/sign_grid.png + signcheck_*.png): only wrist_flex
# (id4) is inverted vs raw ticks. rad = sign * (t - offset) * 2pi/4096; rad
# convention == URDF/sim qpos, so recorded states replay into sim unchanged.
_CALIB = json.loads(Path("assets/servo_calib.json").read_text(encoding="utf-8"))
SIGN = {int(v["joint"]): v["sign"] for v in _CALIB.values()}
OFFSET = {int(v["joint"]): v["offset"] for v in _CALIB.values()}

# real capture 2026-11-02 home pose (REG_PRESENT_POS read-back)
DEFAULT_TICKS = "2031,2068,2192,2102,2071,1838"

# camera candidates -- edit to iterate
OVERHEAD = dict(lookat=(0.145, -0.20, 0.08), azimuth=0.0,
                elevation=-46.0, distance=1.05, fovy=25.0)
WRIST = dict(lookat=(1.638, -0.024, 0.723), azimuth=0.0,
             elevation=19.0, distance=1.5, fovy=65.0)


def set_pose(m, d, ticks):
    for i, (name, t) in enumerate(zip(JOINTS, ticks)):
        adr = m.joint(name).qposadr[0]
        if name == "gripper":
            frac = (t - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED)
            d.qpos[adr] = frac * GRIPPER_RANGE
        else:
            d.qpos[adr] = SIGN[i] * (t - OFFSET[i]) * RAD_PER_TICK
    mujoco.mj_forward(m, d)


def free_cam(spec):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = list(spec["lookat"])
    cam.distance = spec["distance"]
    cam.azimuth = spec["azimuth"]
    cam.elevation = spec["elevation"]
    return cam


def set_fovy(scene, fovy_deg, near=0.005):
    """Set the projection manually. MjvGLCamera frustum_top/bottom are the
    half-extents AT the near plane (verified: default top 0.115 = tan(22.5)*
    0.277 with auto near 0.277), so the absolute write is
    tan(fovy/2)*near. frustum_center must stay 0 (symmetric); a nonzero
    center shifts the view sideways. Auto near 0.277 clips the gripper
    fingers 8-20cm from the lens, hence near=0.005."""
    half = math.tan(math.radians(fovy_deg) / 2) * near
    for gl in scene.camera:  # stereo pair
        gl.frustum_top = half
        gl.frustum_bottom = -half
        gl.frustum_near = near


def render_pair(m, d, tag):
    r = mujoco.Renderer(m, height=480, width=640)
    for name, spec in (("overhead", OVERHEAD), ("wrist", WRIST)):
        r.update_scene(d, camera=free_cam(spec))
        set_fovy(r._scene, spec["fovy"])
        out = OUT / f"fit_{name}_{tag}.png"
        Image.fromarray(r.render()).save(out)
        print("saved", out)
    r.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", default=DEFAULT_TICKS)
    ap.add_argument("--tag", default="r1")
    args = ap.parse_args()
    ticks = [int(t) for t in args.ticks.split(",")]

    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    set_pose(m, d, ticks)
    OUT.mkdir(exist_ok=True)
    render_pair(m, d, args.tag)


if __name__ == "__main__":
    main()
