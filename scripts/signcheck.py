"""Render the 4 tall-arch sign candidates at pose1 from the fitted overhead
cam (+ iso view), 2x2 montages, for direct comparison with pose1_cam2.png.

Sign tuples are (id2 id3 id4 id5) = (shoulder_lift, elbow_flex, wrist_flex,
wrist_roll); + = current servo_calib direction.

  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/signcheck.py
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, "scripts")
from align_cam import (GRIPPER_CLOSED, GRIPPER_OPEN, GRIPPER_RANGE, JOINTS,  # noqa: E402
                       RAD_PER_TICK, SCENE, free_cam, set_fovy)

OUT = Path("data/cam_align")
TICKS = [2027, 801, 3033, 2901, 1962, 1852]  # pose1 == poseB
COMBOS = [("++-+", 1, 1, -1, 1), ("++--", 1, 1, -1, -1),
          ("-+++", -1, 1, 1, 1), ("-++-", -1, 1, 1, -1)]
ARM = JOINTS[:5]  # id1..id5
OVERHEAD = dict(lookat=(0.145, -0.20, 0.08), azimuth=0.0,
                elevation=-46.0, distance=1.05, fovy=25.0)
ISO = dict(lookat=(0.12, -0.02, 0.18), azimuth=110.0,
           elevation=-18.0, distance=1.05, fovy=40.0)


def set_pose_signed(m, d, ticks, signs):
    for name, t, s in zip(JOINTS, ticks, signs):
        adr = m.joint(name).qposadr[0]
        if name == "gripper":
            frac = (t - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED)
            d.qpos[adr] = frac * GRIPPER_RANGE
        else:
            d.qpos[adr] = s * (t - 2048) * RAD_PER_TICK
    mujoco.mj_forward(m, d)


def main():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=240, width=320)
    for view, spec in (("overhead", OVERHEAD), ("iso", ISO)):
        tiles = []
        for label, *signs in COMBOS:
            # signs covers id2..id5; id1 (shoulder_pan) fixed +1
            set_pose_signed(m, d, TICKS, (1,) + tuple(signs) + (1,))
            r.update_scene(d, camera=free_cam(spec))
            set_fovy(r._scene, spec["fovy"])
            img = Image.fromarray(r.render())
            ImageDraw.Draw(img).text((4, 4), label, fill=(255, 255, 0))
            tiles.append(img)
        out = Image.new("RGB", (640, 480))
        for i, t in enumerate(tiles):
            out.paste(t, ((i % 2) * 320, (i // 2) * 240))
        path = OUT / f"signcheck_{view}.png"
        out.save(path)
        print("saved", path, "order:", [c[0] for c in COMBOS])
    r.close()


if __name__ == "__main__":
    main()
