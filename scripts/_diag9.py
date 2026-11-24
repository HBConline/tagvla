"""Render the two mouth-candidate configs + current, look at them."""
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

q_home = np.zeros(6); q_home[5] = P.GRIP_OPEN
za2 = np.array([-0.5, 0.0, 0.85]); za2 /= np.linalg.norm(za2)
q, pe, re = P.solve_point(m, d, ids, np.array([cx + 0.02, cy, 0.11]),
                          q_home, True, za2, 0.5)
q, pe, re = P.solve_point(m, d, ids, np.array([cx, cy, P.PRE_H]),
                          q, False, za2, 0.5)
q, pe, re = P.solve_point(m, d, ids, np.array([cx, cy, grasp_z]),
                          q, False, np.array([0.0, 0.0, 1.0]), 1.0)

# closing direction: jaw vert centroid travel from open to close
gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "finger_jaw_geom")
mid = int(m.geom_dataid[gid])
lo = int(m.mesh_vertadr[mid]); n = int(m.mesh_vertnum[mid])
verts = m.mesh_vert[lo:lo + n].reshape(-1, 3)
for qg, tag in ((P.GRIP_OPEN, "open"), (P.GRIP_CLOSE, "close")):
    qq = q.copy(); qq[5] = qg
    d.qpos[ids.qadr] = qq
    mujoco.mj_forward(m, d)
    R = d.geom_xmat[gid].reshape(3, 3)
    world = (R @ verts.T).T + d.geom_xpos[gid]
    print(f"jaw {tag}: centroid={np.round(world.mean(axis=0), 4)}")
    if tag == "open":
        c_open = world.mean(axis=0)
    else:
        print(f"closing dir = {np.round(world.mean(axis=0) - c_open, 4)}")

r = mujoco.Renderer(m, height=480, width=640)
cam = mujoco.MjvCamera()

CONFIGS = [("current", 0.0, 0.0), ("A", 0.015, -0.030), ("B", 0.025, 0.028)]
for name, sx, sy in CONFIGS:
    d.qpos[ids.cube_qadr:ids.cube_qadr + 3] = (cx + sx, cy + sy, cz)
    d.qpos[ids.cube_qadr + 3:ids.cube_qadr + 7] = (1.0, 0.0, 0.0, 0.0)
    qq = q.copy(); qq[5] = P.GRIP_CLOSE
    d.qpos[ids.qadr] = qq
    mujoco.mj_forward(m, d)
    # side: look along -x at gripper (closing axis y horizontal in view)
    cam.lookat[:] = [cx + sx, cy + sy, 0.045]
    cam.distance = 0.13
    cam.azimuth = 90
    cam.elevation = -10
    r.update_scene(d, camera=cam)
    Image.fromarray(r.render()).save(
        rf"C:\Users\HBC\.claude\jobs\55445a50\tmp\cfg_{name}_side.png")
    # top
    cam.azimuth = 90
    cam.elevation = -88
    cam.distance = 0.12
    r.update_scene(d, camera=cam)
    Image.fromarray(r.render()).save(
        rf"C:\Users\HBC\.claude\jobs\55445a50\tmp\cfg_{name}_top.png")
    print("saved", name)
