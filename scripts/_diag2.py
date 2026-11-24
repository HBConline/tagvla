"""Trace solve_ik iterates at the failing 上空1 target to see why it freezes."""
import sys
sys.path.insert(0, r"D:\sim2sim-soarm101\scripts")
import numpy as np
import mujoco
import pick_place_demo as P

m = mujoco.MjModel.from_xml_path(str(P.SCENE))
d = mujoco.MjData(m)
ids = P.make_ids(m)
q = np.zeros(6)
q[5] = P.GRIP_OPEN
pos = np.array([0.298, 0.001, 0.16])
zt = np.array([-1.0, 0.0, 0.4])
zt /= np.linalg.norm(zt)

for i in range(80):
    tcp, zc = P.tip_pose(m, d, ids, q)
    e = np.concatenate([pos - tcp, zc - zt])
    print(f"{i:3d} pos_e={np.linalg.norm(e[:3]):.4f} rot_e={np.linalg.norm(e[3:]):.4f} "
          f"q={np.round(q[:5], 3)} tip={np.round(tcp, 3)} zc={np.round(zc, 2)}")
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jacp, jacr, tcp, ids.tip)
    j = np.vstack([jacp, jacr])[:, ids.dadr[:5]]
    dq = np.linalg.lstsq(j, e, rcond=1e-2)[0]
    scale = float(np.max(np.abs(dq)))
    if scale > 0.05:
        dq = dq * (0.05 / scale)
    print(f"    dq={np.round(dq, 4)}  j_rank~{np.linalg.matrix_rank(j, tol=1e-4)}")
    q[:5] = np.clip(q[:5] + dq, ids.lo, ids.hi)
