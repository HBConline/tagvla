"""Probe finger-mesh geometry at grasp pose: where are the pads vs the cube?

Mesh geoms collide by CONVEX HULL -- a curved jaw hull fills the pad gap and
smashes the cube. Decide collision-proxy box placement from real numbers.
"""
import sys
sys.path.insert(0, r"D:\sim2sim-soarm101\scripts")
import numpy as np
import mujoco
import pick_place_demo as P

m = mujoco.MjModel.from_xml_path(str(P.SCENE))
d = mujoco.MjData(m)
ids = P.make_ids(m)

# settle cube at demo start pos
d.qpos[ids.cube_qadr:ids.cube_qadr + 3] = P.CUBE0
d.qpos[ids.cube_qadr + 3:ids.cube_qadr + 7] = (1.0, 0.0, 0.0, 0.0)
mujoco.mj_forward(m, d)
for _ in range(400):
    d.qfrc_applied[:] = 0.0
    mujoco.mj_step(m, d)
cx, cy, cz = (float(v) for v in d.xpos[ids.cube])
grasp_z = cz + 0.002
print(f"cube center=({cx:.3f} {cy:.3f} {cz:.3f}) half=0.022 grasp_z={grasp_z:.3f}")

q_home = np.zeros(6)
q_home[5] = P.GRIP_OPEN
# warm chain: 上空2 target keeps us on the demo branch
za2 = np.array([-0.5, 0.0, 0.85])
za2 /= np.linalg.norm(za2)
q, pe, re = P.solve_point(m, d, ids, np.array([cx + 0.02, cy, 0.11]),
                          q_home, True, za2, 0.5)
q, pe, re = P.solve_point(m, d, ids, np.array([cx, cy, P.PRE_H]),
                          q, False, za2, 0.5)
q, pe, re = P.solve_point(m, d, ids, np.array([cx, cy, grasp_z]),
                          q, False, np.array([0.0, 0.0, 1.0]), 1.0)
print(f"grasp solve pos={pe:.4f} rot={re:.4f} q={np.round(q, 3)}")

for grip, gname in ((P.GRIP_OPEN, "OPEN 1.5"), (0.8, "0.8"), (P.GRIP_CLOSE, "CLOSE 0.05")):
    qq = q.copy()
    qq[5] = grip
    d.qpos[ids.qadr] = qq
    mujoco.mj_forward(m, d)
    print(f"\n--- gripper {gname} ---")
    for gname2 in ("moving_jaw_so101_v1", "wrist_roll_follower_so101_v1", "sts3215_03a_v1"):
        found = False
        for gid in range(m.ngeom):
            mesh_id = m.geom_dataid[gid]
            if mesh_id < 0 or m.mesh(mesh_id).name != gname2:
                continue
            # only the gripper_link-side instances (moving jaw body + gripper)
            bname = m.body(m.geom_bodyid[gid]).name
            if bname not in ("gripper_link", "moving_jaw_so101_v1_link"):
                continue
            found = True
            a0 = m.mesh_vertadr[mesh_id]
            verts = m.mesh_vert[a0:a0 + m.mesh_vertnum[mesh_id]].copy()
            R = d.geom_xmat[gid].reshape(3, 3)
            w = verts @ R.T + d.geom_xpos[gid]
            lo, hi = w.min(axis=0), w.max(axis=0)
            print(f"  {gname2:28s} body={bname:24s} "
                  f"AABB x[{lo[0]:.3f},{hi[0]:.3f}] y[{lo[1]:.3f},{hi[1]:.3f}] z[{lo[2]:.3f},{hi[2]:.3f}]")
        if not found:
            print(f"  {gname2:28s} (not found on gripper bodies)")
    # where are candidate proxy centers? gap between jaws along each axis
    for gname2 in ("moving_jaw_so101_v1", "wrist_roll_follower_so101_v1"):
        for gid in range(m.ngeom):
            mesh_id = m.geom_dataid[gid]
            if mesh_id < 0 or m.mesh(mesh_id).name != gname2:
                continue
            bname = m.body(m.geom_bodyid[gid]).name
            if bname not in ("gripper_link", "moving_jaw_so101_v1_link"):
                continue
            a0 = m.mesh_vertadr[mesh_id]
            verts = m.mesh_vert[a0:a0 + m.mesh_vertnum[mesh_id]].copy()
            R = d.geom_xmat[gid].reshape(3, 3)
            w = verts @ R.T + d.geom_xpos[gid]
            # vertices nearest the cube center
            dist = np.linalg.norm(w - np.array([cx, cy, cz]), axis=1)
            k = dist.argmin()
            print(f"  nearest {gname2:26s} vert to cube center: "
                  f"{np.round(w[k], 3)} dist={dist[k]:.3f}")
