"""Render grasp pose from overhead + wrist cam: see where fingers sit vs cube."""
import sys
sys.path.insert(0, r"D:\sim2sim-soarm101\scripts")
import numpy as np
import mujoco
import pick_place_demo as P
from PIL import Image

m = P.load_scene()
d = mujoco.MjData(m)
ids = P.make_ids(m)

d.qpos[ids.cube_qadr:ids.cube_qadr + 3] = P.CUBE0
d.qpos[ids.cube_qadr + 3:ids.cube_qadr + 7] = (1.0, 0.0, 0.0, 0.0)
mujoco.mj_forward(m, d)
for _ in range(int(0.8 / m.opt.timestep)):
    d.qfrc_applied[:] = 0.0
    mujoco.mj_step(m, d)
cx, cy, cz = (float(v) for v in d.xpos[ids.cube])
grasp_z = cz + 0.002

q_home = np.zeros(6)
q_home[5] = P.GRIP_OPEN
za2 = np.array([-0.5, 0.0, 0.85])
za2 /= np.linalg.norm(za2)
q, pe, re = P.solve_point(m, d, ids, np.array([cx + 0.02, cy, 0.11]),
                          q_home, True, za2, 0.5)
q, pe, re = P.solve_point(m, d, ids, np.array([cx, cy, P.PRE_H]),
                          q, False, za2, 0.5)
q, pe, re = P.solve_point(m, d, ids, np.array([cx, cy, grasp_z]),
                          q, False, np.array([0.0, 0.0, 1.0]), 1.0)

r = mujoco.Renderer(m, height=480, width=640)
for grip, gname in ((P.GRIP_OPEN, "open"), (P.GRIP_CLOSE, "close")):
    qq = q.copy()
    qq[5] = grip
    d.qpos[ids.qadr] = qq
    mujoco.mj_forward(m, d)
    for cam in ("overhead_cam", "wrist_cam"):
        r.update_scene(d, camera=cam)
        img = r.render()
        Image.fromarray(img).save(rf"C:\Users\HBC\.claude\jobs\55445a50\tmp\{gname}_{cam}.png")
        print("saved", gname, cam)
# side view via free camera
cam = mujoco.MjvCamera()
cam.lookat[:] = [cx, cy, 0.05]
cam.distance = 0.35
cam.azimuth = 90
cam.elevation = -15
for grip, gname in ((P.GRIP_OPEN, "open"), (P.GRIP_CLOSE, "close")):
    qq = q.copy()
    qq[5] = grip
    d.qpos[ids.qadr] = qq
    mujoco.mj_forward(m, d)
    r.update_scene(d, camera=cam)
    img = r.render()
    Image.fromarray(img).save(rf"C:\Users\HBC\.claude\jobs\55445a50\tmp\{gname}_side.png")
    print("saved", gname, "side")
