"""Reachability probe: fixed orientation error (no antipodal degeneracy),
grid of tip heights at pick/place xy, both solution families seeded."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "assets" / "so101_mesh" / "so101_scene.xml"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL = ARM + ["gripper"]
TCP_LOCAL = np.array([-0.0079, -0.000218121, -0.0981274])

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)
ids = SimpleNamespace()
ids.qadr = [m.joint(n).qposadr[0] for n in ALL]
ids.dadr = [m.joint(n).dofadr[0] for n in ALL]
ids.lo = np.array([m.joint(n).range[0] for n in ARM])
ids.hi = np.array([m.joint(n).range[1] for n in ARM])
ids.tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper_link")


def solve_ik(pos, q_init, iters=500):
    q = np.array(q_init, dtype=float)
    best, best_err = q.copy(), 1e9
    for _ in range(iters):
        d.qpos[ids.qadr] = q
        mujoco.mj_forward(m, d)
        r = d.xmat[ids.tip].reshape(3, 3)
        t = d.xpos[ids.tip] + r @ TCP_LOCAL
        zc = r[:, 2]
        e = np.concatenate([np.asarray(pos) - t,
                            0.6 * (np.cross(zc, (0, 0, 1))
                                   + 0.5 * (zc - np.array([0, 0, 1])))])
        err = float(np.linalg.norm(e[:3]) + np.linalg.norm(e[3:]))
        if err < best_err:
            best, best_err = q.copy(), err
        if np.linalg.norm(e[:3]) < 0.002 and np.linalg.norm(e[3:]) < 0.05:
            break
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, jacr, t, ids.tip)
        j = np.vstack([jacp, jacr])[:, ids.dadr[:5]]
        dq = j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), e)
        q[:5] = np.clip(q[:5] + np.clip(dq, -0.05, 0.05), ids.lo, ids.hi)
    d.qpos[ids.qadr] = best
    mujoco.mj_forward(m, d)
    r = d.xmat[ids.tip].reshape(3, 3)
    t = d.xpos[ids.tip] + r @ TCP_LOCAL
    return best, best_err, t, r[:, 2]


rng = np.random.default_rng(1)
families = [
    np.array([0.0, -0.17, 0.5, 1.2, 0.86, 1.5]),    # elbow-down-ish
    np.array([0.0, 0.9, -1.2, -0.6, 0.0, 1.5]),     # elbow-up-ish
    np.array([0.0, -1.2, 1.5, 1.0, 0.0, 1.5]),
    np.array([0.0, 1.2, -1.4, 1.5, 0.0, 1.5]),
]
for xy in [(0.20, 0.0), (0.14, -0.14)]:
    print(f"\nxy={xy}:")
    for z in (0.032, 0.06, 0.08, 0.10, 0.13, 0.16):
        pos = (xy[0], xy[1], z)
        best, best_err, t, zax = None, 1e9, None, None
        seeds = list(families) + [np.append(rng.uniform(ids.lo, ids.hi), 1.5)
                                  for _ in range(6)]
        for s in seeds:
            q, err, tt, zz = solve_ik(pos, s)
            if err < best_err:
                best, best_err, t, zax = q, err, tt, zz
        ok = "OK " if best_err < 0.03 else "NO "
        print(f"  z={z:.3f} {ok} err={best_err:.4f} tcp={np.round(t, 3)} "
              f"zaxis={np.round(zax, 2)} q={np.round(best[:5], 2)}")
