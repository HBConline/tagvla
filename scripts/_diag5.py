"""Why attach gate fails: print live TCP, cube pos, rel at 闭爪 time."""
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
print(f"cube settled=({cx:.3f} {cy:.3f} {cz:.3f}) grasp_z={grasp_z:.3f}")

q_home = np.zeros(6)
q_home[5] = P.GRIP_OPEN
za1 = np.array([-1.0, 0.0, 0.4]); za1 /= np.linalg.norm(za1)
za2 = np.array([-0.5, 0.0, 0.85]); za2 /= np.linalg.norm(za2)
goals = [
    ("上空1", (cx + 0.10, cy, 0.16), P.GRIP_OPEN, 0, "joint", za1, 0.3),
    ("上空2", (cx + 0.02, cy, 0.11), P.GRIP_OPEN, 0, "cart", za2, 0.5),
    ("预抓", (cx, cy, P.PRE_H), P.GRIP_OPEN, 0, "cart", P.Z_UP, 1.0),
    ("下探", (cx, cy, grasp_z), P.GRIP_OPEN, 0, "cart", P.Z_UP, 1.0),
    ("闭爪", (cx, cy, grasp_z), P.GRIP_CLOSE, 500, "cart", P.Z_UP, 1.0),
]
samples = P.plan(m, d, ids, goals, q_home)
if samples is None:
    print("PLAN FAIL")
    sys.exit(1)

d.qpos[ids.qadr] = q_home
mujoco.mj_forward(m, d)
q_from = d.qpos[ids.qadr].copy()
for s in samples:
    n = max(2, int(np.max(np.abs(s["q"] - q_from)) / P.MOVE_STEP))
    for q in np.linspace(q_from, s["q"], n):
        qc = q.copy()
        qc[5] = s["grip"]
        P.servo(m, d, qc, ids)
    for _ in range(s["hold"]):
        qc = s["q"].copy()
        qc[5] = s["grip"]
        P.servo(m, d, qc, ids)
    q_from = s["q"]
    act = d.qpos[ids.qadr].copy()
    # tip_pose writes d.qpos -- save/restore or it forges the live state
    saved = d.qpos.copy()
    tcp_p, r_p = P.tip_pose(m, d, ids, s["q"])
    d.qpos[:] = saved
    mujoco.mj_forward(m, d)
    tcp_a, r_a = P.live_tcp(d, ids)
    print(f"[{s['label']}] n={n} cmd={np.round(s['q'], 3)} act={np.round(act, 3)} "
          f"| tip_cmd={np.round(tcp_p, 3)} tip_act={np.round(tcp_a, 3)} "
          f"| qerr={np.round(s['q'] - act, 3)}", flush=True)

tcp, r = P.live_tcp(d, ids)
qadr = ids.cube_qadr
cube = d.qpos[qadr:qadr + 3].copy()
rel = r.T @ (cube - tcp)
print(f"\n=== after 闭爪 ===")
print(f"tcp   = {np.round(tcp, 4)}")
print(f"cube  = {np.round(cube, 4)}")
print(f"world diff = {np.round(cube - tcp, 4)}")
print(f"rel(tcp frame) = {np.round(rel, 4)}")
print(f"gate: |rel[:2]|={np.linalg.norm(rel[:2]):.4f} <0.025  "
      f"|rel[2]|={abs(rel[2]):.4f} <0.045")
print(f"q_arm = {np.round(d.qpos[ids.qadr], 3)}")
print(f"zaxis = {np.round(r[:, 2], 3)}")
