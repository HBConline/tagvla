"""Refined mouth-center scan around candidate A (visual confirmed straddle).
Feasible band center = new TCP_LOCAL."""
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

q_home = np.zeros(6); q_home[5] = P.GRIP_OPEN
za2 = np.array([-0.5, 0.0, 0.85]); za2 /= np.linalg.norm(za2)
q, pe, re = P.solve_point(m, d, ids, np.array([cx + 0.02, cy, 0.11]),
                          q_home, True, za2, 0.5)
q, pe, re = P.solve_point(m, d, ids, np.array([cx, cy, P.PRE_H]),
                          q, False, za2, 0.5)
q, pe, re = P.solve_point(m, d, ids, np.array([cx, cy, grasp_z]),
                          q, False, np.array([0.0, 0.0, 1.0]), 1.0)
R_grip = P.tip_pose(m, d, ids, q)[1]          # z axis -- need full rot
d.qpos[ids.qadr] = q
mujoco.mj_forward(m, d)
R_full = d.xmat[ids.tip].reshape(3, 3)

finger_world = {}
for gname in ("finger_fixed_geom", "finger_jaw_geom"):
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
    mid = int(m.geom_dataid[gid])
    lo = int(m.mesh_vertadr[mid]); n = int(m.mesh_vertnum[mid])
    finger_world[gname] = (gid, m.mesh_vert[lo:lo + n].reshape(-1, 3))


def depths(cube_pos, qg):
    qq = q.copy(); qq[5] = qg
    d.qpos[ids.qadr] = qq
    mujoco.mj_forward(m, d)
    out = []
    for gname in ("finger_fixed_geom", "finger_jaw_geom"):
        gid, verts = finger_world[gname]
        R = d.geom_xmat[gid].reshape(3, 3)
        world = (R @ verts.T).T + d.geom_xpos[gid]
        rel = world - np.asarray(cube_pos)
        pen = np.max(np.abs(rel) - half, axis=1)
        out.append(float(pen.min()))
    return out


pts = []
for sx in np.linspace(-0.010, 0.045, 23):
    for sy in np.linspace(-0.050, -0.010, 17):
        cpos = np.array([cx + sx, cy + sy, cz])
        fo, jo = depths(cpos, P.GRIP_OPEN)
        fc, jc = depths(cpos, P.GRIP_CLOSE)
        # GRIP_CLOSE retunes later: require everything clean EXCEPT the jaw
        # at close (its bite is set by the close angle, not the position)
        score = min(fo, jo, fc)
        if score > 0:
            pts.append((score, sx, sy, fo, jo, fc, jc))

print(f"clean pts {len(pts)}")
if pts:
    pts.sort(reverse=True)
    s, sx, sy, fo, jo, fc, jc = pts[0]
    print(f"best score={s*1000:.2f}mm at ({sx:+.4f},{sy:+.4f}) "
          f"open({fo*1000:.1f},{jo*1000:.1f}) closefix={fc*1000:.1f} "
          f"jaw_close={jc*1000:+.1f}")
    c = np.array([sx, sy])
    shift_grip = R_full.T @ np.array([c[0], c[1], 0.0])
    new_tcp = P.TCP_LOCAL + shift_grip
    print(f"shift in gripper frame = {np.round(shift_grip, 5)}")
    print(f"new TCP_LOCAL = {np.round(new_tcp, 6)}")

    # retune GRIP_CLOSE at this center: jaw depth sweep
    print("\nGRIP_CLOSE sweep at new center:")
    best_q = None
    for qg in np.linspace(1.2, 0.05, 47):
        cpos = np.array([cx + sx, cy + sy, cz])
        d.qpos[ids.cube_qadr:ids.cube_qadr + 3] = cpos
        _, jd = (None, depths(cpos, qg)[1])
        print(f"  q={qg:.2f} jaw_depth={jd*1000:+.2f}mm")
        if best_q is None and -0.001 <= jd <= 0:
            best_q = qg
    print(f"GRIP_CLOSE -> {best_q}")

    # render the center config
    r = mujoco.Renderer(m, height=480, width=640)
    d.qpos[ids.cube_qadr:ids.cube_qadr + 3] = (cx + sx, cy + sy, cz)
    d.qpos[ids.cube_qadr + 3:ids.cube_qadr + 7] = (1.0, 0.0, 0.0, 0.0)
    qq = q.copy(); qq[5] = P.GRIP_CLOSE
    d.qpos[ids.qadr] = qq
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [cx + sx, cy + sy, 0.045]
    cam.distance = 0.13; cam.azimuth = 90; cam.elevation = -10
    r.update_scene(d, camera=cam)
    Image.fromarray(r.render()).save(
        r"C:\Users\HBC\.claude\jobs\55445a50\tmp\cfg_center_side.png")
    cam.elevation = -88; cam.distance = 0.12
    r.update_scene(d, camera=cam)
    Image.fromarray(r.render()).save(
        r"C:\Users\HBC\.claude\jobs\55445a50\tmp\cfg_center_top.png")
    print("saved center renders")
