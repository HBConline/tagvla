"""Find the TRUE mouth center: shift the cube around the fixed grasp pose and
find where neither finger mesh clips it.

Diag7 verdict: finger_fixed_geom has 3910 verts INSIDE the cube (20.7mm deep
at cube center) -- the cube currently sits inside the fixed finger's solid
body. The gripper mouth is NOT at TCP_LOCAL; find where it is.
"""
import sys
sys.path.insert(0, r"D:\sim2sim-soarm101\scripts")
import numpy as np
import mujoco
import pick_place_demo as P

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

# cache finger verts in gripper(wrist) frame? -- world frame is fine, arm fixed
finger_world = {}
for gname in ("finger_fixed_geom", "finger_jaw_geom"):
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
    mid = int(m.geom_dataid[gid])
    lo = int(m.mesh_vertadr[mid]); n = int(m.mesh_vertnum[mid])
    finger_world[gname] = (gid, m.mesh_vert[lo:lo + n].reshape(-1, 3))


def depths(cube_pos, qg):
    """(fixed_depth, jaw_depth): min vert penetration (<0 = inside cube)."""
    qq = q.copy(); qq[5] = qg
    d.qpos[ids.qadr] = qq
    mujoco.mj_forward(m, d)
    out = []
    for gname in ("finger_fixed_geom", "finger_jaw_geom"):
        gid, verts = finger_world[gname]
        R = d.geom_xmat[gid].reshape(3, 3)
        world = (R @ verts.T).T + d.geom_xpos[gid]
        rel = world - np.asarray(cube_pos)
        pen = np.max(np.abs(rel) - half, axis=1)   # <0 inside
        out.append(float(pen.min()))
    return out


ok_regions = []
print("shift(x,y in gripper frame)  open(fix,jaw)  close(fix,jaw)   mm")
for sx in np.linspace(-0.030, 0.030, 25):
    for sy in np.linspace(-0.030, 0.030, 25):
        cpos = np.array([cx + sx, cy + sy, cz])
        fo, jo = depths(cpos, P.GRIP_OPEN)
        fc, jc = depths(cpos, 0.11)
        if fo >= 0 and jo >= 0 and fc >= 0 and -0.002 <= jc <= 0:
            ok_regions.append((sx, sy, fo, jo, fc, jc))
            print(f"({sx:+.3f},{sy:+.3f})  open({fo*1000:+.1f},{jo*1000:+.1f})  "
                  f"close({fc*1000:+.1f},{jc*1000:+.1f})")

if ok_regions:
    arr = np.array([(r[0], r[1]) for r in ok_regions])
    center = arr.mean(axis=0)
    print(f"\n可行区 {len(ok_regions)} 点, bounds x[{arr[:,0].min():+.3f},"
          f"{arr[:,0].max():+.3f}] y[{arr[:,1].min():+.3f},{arr[:,1].max():+.3f}]")
    print(f"mouth center offset in gripper frame = ({center[0]:+.4f}, {center[1]:+.4f})")
    print(f"new TCP_LOCAL = {np.round(P.TCP_LOCAL + np.array([center[0], center[1], 0.0]), 6)}")
else:
    print("\n无可行区: 方块对这个爪太大或形状不配")
    # diagnose: best max-min point
    best = None
    for sx in np.linspace(-0.030, 0.030, 25):
        for sy in np.linspace(-0.030, 0.030, 25):
            cpos = np.array([cx + sx, cy + sy, cz])
            fo, jo = depths(cpos, P.GRIP_OPEN)
            fc, jc = depths(cpos, 0.11)
            score = min(fo, jo, fc, jc + 0.001)
            if best is None or score > best[0]:
                best = (score, sx, sy, fo, jo, fc, jc)
    print(f"best point score={best[0]*1000:.1f}mm at ({best[1]:+.3f},{best[2]:+.3f}) "
          f"open({best[3]*1000:+.1f},{best[4]*1000:+.1f}) close({best[5]*1000:+.1f},{best[6]*1000:+.1f})")
