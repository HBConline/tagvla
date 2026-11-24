"""Solve the static cam0 pose from two real captures at known arm poses.

The cam0 webcam is WORLD-fixed (verified: wall texture static across a 75-deg
wrist move). Its 6 params (pos, az, el, fovy) are solved by least squares on
finger-tip pixel correspondences in home_wrist.png + before_cam0.png:

    tip px  = project(tip_world(P, ticks), cam)

Finger tips = max-x vertex cluster of the moving_jaw and wrist_roll_follower
meshes, expressed per pose via FK (the moving jaw moves with gripper q).
"""
import math
import sys

import mujoco
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, "scripts")
from align_cam import set_pose  # noqa: E402

SCENE = "assets/so101_mesh/so101_scene.xml"
POSES = {
    "home": "2031,2068,2192,2102,2071,1838",
    "poseB": "2027,801,3033,2901,1962,1852",
}
# measured prong (finger tip) APEX tops in the real captures, px (u, v),
# corrected to the round-tip center by +12px (tip radius ~5mm at 0.2-0.3m).
# Image-left prong = moving_jaw tip (jaw sits at +y, camera right ~ -y).
REAL_TIPS = {
    "home": {"R": (207.0, 429.0), "L": (298.0, 429.0)},
    "poseB": {"R": (195.0, 382.0), "L": (328.0, 394.0)},
}
TIP_MESHES = {"L": "wrist_roll_follower_so101_v1", "R": "moving_jaw_so101_v1"}


def tip_points(m, d, ticks):
    """World-space finger tip points.

    Gripper-frame anatomy (AABB probe): fingers extend along -z (tips at
    z ~ -0.105), jaw on the +x side, fixed finger on the -x side of the
    wrist_roll_follower mesh. Tip = min-z vertex cluster of each side.
    """
    set_pose(m, d, ticks)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper_link")
    R_b = d.xmat[bid].reshape(3, 3)
    p_b = d.xpos[bid]
    out = {}
    for side, mesh in TIP_MESHES.items():
        mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, mesh)
        adr, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        verts = m.mesh_vert[adr:adr + n]
        gid = next(g for g in range(m.ngeom) if m.geom_dataid[g] == mid)
        R_g = d.geom_xmat[gid].reshape(3, 3)
        verts_g = (verts @ R_g.T + d.geom_xpos[gid] - p_b) @ R_b  # -> gripper frame
        if side == "L":  # fixed finger: -x side of the follower mesh
            sel = verts_g[verts_g[:, 0] < -0.015]
        else:            # moving jaw: whole mesh is one finger
            sel = verts_g
        zmin = sel[:, 2].min()
        cluster = sel[sel[:, 2] < zmin + 0.006]
        p_g = cluster.mean(axis=0)
        out[side] = p_b + R_b @ p_g
    return out


def project(p, cam_pos, fwd, right, up, f_px):
    rel = p - cam_pos
    z = float(np.dot(rel, fwd))
    u = 320.0 + f_px * float(np.dot(rel, right)) / z
    v = 240.0 - f_px * float(np.dot(rel, up)) / z
    return u, v


def unpack(x):
    pos = x[:3]
    az, el, fovy = math.radians(x[3]), math.radians(x[4]), x[5]
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
                    math.sin(el)])
    up0 = np.array([0.0, 0.0, 1.0])
    up = up0 - np.dot(up0, fwd) * fwd
    up /= np.linalg.norm(up)
    right = np.cross(fwd, up)
    f_px = 240.0 / math.tan(math.radians(fovy) / 2)
    return pos, fwd, right, up, f_px


def main():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    tips = {k: tip_points(m, d, [int(t) for t in v.split(",")])
            for k, v in POSES.items()}
    for k, v in tips.items():
        print(k, {s: np.round(p, 4).tolist() for s, p in v.items()})

    def residuals(x):
        pos, fwd, right, up, f_px = unpack(x)
        res = []
        for pose, sides in REAL_TIPS.items():
            for side, (u_r, v_r) in sides.items():
                u, v = project(tips[pose][side], pos, fwd, right, up, f_px)
                res += [u - u_r, v - v_r]
        return res

    lo = np.array([-0.30, -0.30, 0.08, -40.0, -30.0, 30.0])
    hi = np.array([0.40, 0.15, 0.55, 30.0, 30.0, 85.0])
    starts = [
        np.array([0.13, -0.047, 0.28, -3.0, -2.0, 45.0]),
        np.array([0.00, -0.10, 0.25, -10.0, -8.0, 55.0]),
        np.array([0.25, -0.05, 0.20, 0.0, 0.0, 60.0]),
        np.array([-0.15, -0.10, 0.22, -8.0, -12.0, 40.0]),
        np.array([0.10, 0.05, 0.30, 5.0, -5.0, 70.0]),
    ]
    names = ["cx", "cy", "cz", "az", "el", "fovy"]
    best = None
    for x0 in starts:
        sol = least_squares(residuals, x0, bounds=(lo, hi), max_nfev=20000)
        rms = float(np.sqrt(np.mean(np.array(sol.fun) ** 2)))
        print("start", np.round(x0, 2).tolist(), "-> rms", round(rms, 1),
              "x", np.round(sol.x, 3).tolist())
        if best is None or rms < best[0]:
            best = (rms, sol)
    rms, sol = best
    print("BEST solution:")
    for n, v in zip(names, sol.x):
        print(f"  {n} = {v:.4f}")
    print("rms px:", rms)
    print("residuals:", np.round(sol.fun, 1).tolist())


if __name__ == "__main__":
    main()
