"""Find GRIP_CLOSE: jaw angle where the pads hug the cube, not through it.

every-embodied closes its prismatic fingers to a width-matched GRIPPER_CLOSE
(fingers stop AT the cube faces), so nothing clips even though the cube
collides with nothing but the floor. Our GRIP_CLOSE=0.05 drives the jaw
through the cube center -- visible mesh clipping. Sweep jaw angle at the
planned grasp pose and measure pad-to-cube hull distance.
"""
import sys
sys.path.insert(0, r"D:\sim2sim-soarm101\scripts")
import numpy as np
import mujoco
import pick_place_demo as P

m = P.load_scene()
d = mujoco.MjData(m)
ids = P.make_ids(m)

gid_fixed = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "finger_fixed_geom")
gid_jaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "finger_jaw_geom")
gid_cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "red_cube_geom")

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
q, pos_e, rot_e = P.solve_point(m, d, ids, (cx, cy, grasp_z), q_home,
                                True, P.Z_UP, 1.0)
print(f"grasp q={np.round(q, 3)} pos_e={pos_e:.4f} rot_e={rot_e:.4f}")

print("jaw_q  dist_jaw  dist_fixed")
best = None
for qg in np.linspace(1.4, 0.05, 55):
    qq = q.copy()
    qq[5] = qg
    d.qpos[ids.qadr] = qq
    mujoco.mj_forward(m, d)
    dj = mujoco.mj_geomDistance(m, d, gid_jaw, gid_cube, 0.5, None)
    df = mujoco.mj_geomDistance(m, d, gid_fixed, gid_cube, 0.5, None)
    if best is None and dj < 0.002:
        best = (qg, dj, df)
    print(f"{qg:5.2f}  {dj:8.4f}  {df:8.4f}")
if best:
    print(f"\njaw touches cube at q={best[0]:.2f} (dj={best[1]:.4f}, "
          f"fixed gap={best[2]:.4f})")
    print(f"建议 GRIP_CLOSE = {max(best[0] - 0.03, 0.0):.2f} (再收 2-3mm 视觉咬合)")
