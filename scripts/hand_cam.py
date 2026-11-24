"""Hand-tune a camera in the interactive MuJoCo viewer against a real capture.

Mouse: left-drag = orbit, right-drag = pan, scroll = zoom (distance).
fovy is fixed per launch (viewer cannot change it live) -- tune with --fovy.
Every 2 s the current spec prints; on window close it saves
data/cam_align/hand_cam.json and the XML pos/quat/fovy line.

  set "PYTHONUTF8=1" && D:/Miniconda3/python.exe scripts/hand_cam.py --ticks pose1
  set "PYTHONUTF8=1" && D:/Miniconda3/python.exe scripts/hand_cam.py --ticks home --fovy 20

Compare against data/cam_align/pose1_cam2.png (fresh capture) or
home_overhead.png -- open it in a photo viewer next to the MuJoCo window.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer

sys.path.insert(0, "scripts")
from align_cam import SCENE, set_pose  # noqa: E402
from bake_cam import cam_quat  # noqa: E402

OUT = Path("data/cam_align")
TICKS = {
    "pose1": "2027,801,3033,2901,1962,1852",
    "home": "2031,2068,2192,2102,2071,1838",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", default="pose1",
                    help="pose1 | home | comma list")
    ap.add_argument("--fovy", type=float, default=17.5)
    ap.add_argument("--tag", default="hand_cam")
    args = ap.parse_args()
    ticks = TICKS.get(args.ticks, args.ticks)

    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    set_pose(m, d, [int(t) for t in ticks.split(",")])
    m.vis.global_.fovy = args.fovy

    print(f"pose ticks={ticks} fovy={args.fovy}")
    print("mouse: L-drag=orbit  R-drag=pan  scroll=zoom")
    print("close window when the view matches the real capture")

    spec = None
    with mujoco.viewer.launch_passive(m, d) as v:
        last = None
        t0 = time.time()
        while v.is_running():
            v.sync()
            time.sleep(0.05)
            if time.time() - t0 < 2.0:
                continue
            t0 = time.time()
            cam = v.cam
            cur = dict(lookat=[round(float(x), 4) for x in cam.lookat],
                       azimuth=round(float(cam.azimuth), 2),
                       elevation=round(float(cam.elevation), 2),
                       distance=round(float(cam.distance), 4),
                       fovy=args.fovy)
            if cur != last:
                last = cur
                spec = cur
                print("cam:", json.dumps(cur), flush=True)

    if spec is None:
        print("no camera change observed; nothing saved")
        return
    la, az, el = spec["lookat"], spec["azimuth"], spec["elevation"]
    pos = (la[0] - spec["distance"] * math.cos(math.radians(el)) *
           math.cos(math.radians(az)),
           la[1] - spec["distance"] * math.cos(math.radians(el)) *
           math.sin(math.radians(az)),
           la[2] - spec["distance"] * math.sin(math.radians(el)))
    q, _ = cam_quat((pos[0], pos[1], pos[2], az, el, spec["fovy"]))
    out = dict(spec, pos=[round(float(x), 4) for x in pos],
               quat=[round(float(x), 4) for x in q])
    path = OUT / f"{args.tag}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", path)
    print(f'XML: pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
          f'quat="{q[0]:.4f} {q[1]:.4f} {q[2]:.4f} {q[3]:.4f}" '
          f'fovy="{spec["fovy"]:.2f}"')


if __name__ == "__main__":
    main()
