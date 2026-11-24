"""Exact clip diagnosis: which finger mesh vertices sit INSIDE the cube box,
and straight-on renders (no parallax lies)."""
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
half = np.array([0.022, 0.022, 0.022])

q_home = np.zeros(6)
q_home[5] = P.GRIP_OPEN
za2 = np.array([-0.5, 0.0, 0.85]); za2 /= np.linalg.norm(za2)
q, pe, re = P.solve_point(m, d, ids, np.array([cx + 0.02, cy, 0.11]),
                          q_home, True, za2, 0.5)
q, pe, re = P.solve_point(m, d, ids, np.array([cx, cy, P.PRE_H]),
                          q, False, za2, 0.5)
q, pe, re = P.solve_point(m, d, ids, np.array([cx, cy, grasp_z]),
                          q, False, np.array([0.0, 0.0, 1.0]), 1.0)

FINGER_GEOMS = ["finger_fixed_geom", "finger_jaw_geom"]


def clip_report(qg):
    qq = q.copy()
    qq[5] = qg
    d.qpos[ids.qadr] = qq
    mujoco.mj_forward(m, d)
    cpos = d.xpos[ids.cube]
    print(f"\n--- jaw q={qg} cube={np.round(cpos, 4)} ---")
    for gname in FINGER_GEOMS:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
        mid = int(m.geom_dataid[gid])
        lo = int(m.mesh_vertadr[mid]); n = int(m.mesh_vertnum[mid])
        verts = m.mesh_vert[lo:lo + n].reshape(-1, 3)
        R = d.geom_xmat[gid].reshape(3, 3)
        world = (R @ verts.T).T + d.geom_xpos[gid]
        rel = world - cpos
        inside = np.all(np.abs(rel) < half, axis=1)
        # signed penetration: how far past each face (max over axes)
        pen = np.max(np.abs(rel) - half, axis=1)   # <0 inside
        n_in = int(inside.sum())
        if n_in:
            worst = pen[inside].min()
            loc = rel[inside][np.argmin(pen[inside])]
            print(f"  {gname}: {n_in} verts INSIDE cube, worst={worst*1000:.1f}mm "
                  f"at rel={np.round(loc, 4)}")
        else:
            clear = (-pen).min() if (pen < 0).any() else pen.min()
            gap = float(np.min(np.abs(rel).max(axis=1) - half)) if False else float(pen.min())
            print(f"  {gname}: clean, min clearance={gap*1000:.1f}mm")

for qg in (P.GRIP_OPEN, P.GRIP_CLOSE, 0.30, 0.15, 0.11, 0.05):
    clip_report(qg)

# straight-on views: side at elevation 0, and top close-up
r = mujoco.Renderer(m, height=480, width=640)
qq = q.copy(); qq[5] = P.GRIP_CLOSE
d.qpos[ids.qadr] = qq
mujoco.mj_forward(m, d)

cam = mujoco.MjvCamera()
cam.lookat[:] = [cx, cy, 0.035]
cam.distance = 0.16
cam.azimuth = 90
cam.elevation = 0
r.update_scene(d, camera=cam)
Image.fromarray(r.render()).save(
    r"C:\Users\HBC\.claude\jobs\55445a50\tmp\close_side_flat.png")
print("saved close_side_flat")

cam.azimuth = 0
cam.elevation = -89
cam.lookat[:] = [cx, cy, 0.03]
cam.distance = 0.14
r.update_scene(d, camera=cam)
Image.fromarray(r.render()).save(
    r"C:\Users\HBC\.claude\jobs\55445a50\tmp\close_top.png")
print("saved close_top")
