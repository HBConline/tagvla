"""Eye-in-hand calibration: wrist camera extrinsic T_gripper_cam.

Tag on the gripper is NOT the target (it is rigid to the camera and would
degenerate the solve). The static A4 sheet's id=12 (80 mm) is the target:
move the arm through N poses, record FK (gripper pose in the MuJoCo world
frame) + PnP (target pose in the camera frame), then cv2.calibrateHandEye.

Safety: small joint excursions around home, 1.6 s settle, gripper never
moves. Clear the desk first.

  .venv/Scripts/python scripts/hand_eye_calib.py            # run
  .venv/Scripts/python scripts/hand_eye_calib.py --dry      # no serial
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from calibrate_all import (  # noqa: E402
    BAUD, IDS_ALL, JOINTS, PORT, REG_GOAL_POS, REG_PRESENT_POS, RAD_PER_TICK,
    apply_ticks, load_calib, open_chain, read_present,
)

SCENE = ROOT / "assets" / "so101_mesh" / "so101_scene.xml"
INTR = Path(r"C:\Users\HBC\Desktop\work\cam\cam0_wrist_intrinsics.json")
OUT = Path(r"C:\Users\HBC\Desktop\work\cam\hand_eye.json")

HOME = [2031, 2068, 2192, 2102, 2071, 1838]  # pan, lift, elbow, flex, roll, grip
# 8 poses: vary lift/elbow/flex/roll for rotation diversity; pan stays put
# gentle excursions around home so the sheet stays in the wrist FOV
POSES = [
    [2031, 2068, 2192, 2102, 2071, 1838],  # home
    [2031, 2010, 2250, 2250, 2071, 1838],  # small lift+flex A
    [2031, 2130, 2130, 1950, 2071, 1838],  # small lift+flex B
    [2031, 2068, 2192, 2102, 1870, 1838],  # roll -200
    [2031, 2068, 2192, 2102, 2270, 1838],  # roll +200
    [2031, 2020, 2230, 2180, 1930, 1838],  # combined A
    [2031, 2120, 2150, 2020, 2210, 1838],  # combined B
    [2031, 2068, 2192, 2000, 2071, 1838],  # flex -100
]
TARGET_ID = 14  # sheet-only id (gripper carries id13) — no ambiguity
TARGET_BORDER = 0.022 * 0.8  # pool tag full 22 mm, black border 0.8 frac


def tcp_transform(m, d, ticks, calib, g_closed, g_open):
    """Real ticks -> (R, t) of gripper_link in model world frame."""
    apply_ticks(m, d, ticks, calib, g_closed, g_open)
    mujoco.mj_forward(m, d)
    bid = m.body("gripper_link").id
    R = d.xmat[bid].reshape(3, 3).copy()
    t = d.xpos[bid].copy()
    return R, t


def detect_target(gray, K, dist):
    """Repo convention: tag_object_points (BL,BR,TR,TL) + cyclic shifts
    + depth sanity gate; distortion coefficients passed through."""
    from apriltag_pose import (
        detect_faces, _get_detector, tag_object_points,
    )
    for d in detect_faces(gray, _get_detector()):
        if d.tag_id != TARGET_ID:
            continue
        objp = tag_object_points(TARGET_BORDER).astype(np.float32)
        imgp = d.corners.astype(np.float32)
        for shift in range(4):
            obj = np.roll(objp, shift, axis=0)
            ok, rvec, tvec = cv2.solvePnP(
                obj, imgp, K, dist,
                flags=(cv2.SOLVEPNP_IPPE_SQUARE if shift == 0
                       else cv2.SOLVEPNP_ITERATIVE))
            if ok and 0.05 < float(np.asarray(tvec).ravel()[2]) < 8.0:
                R, _ = cv2.Rodrigues(rvec)
                return R, tvec.reshape(3), float(d.decision_margin)
    return None


def grab_wrist():
    cap = cv2.VideoCapture(0, cv2.CAP_ANY)
    if not cap.isOpened():
        raise RuntimeError("wrist camera open failed")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    frame = None
    for _ in range(20):
        ok, f = cap.read()
        if ok and f is not None and f.mean() > 3:
            frame = f
            break
        time.sleep(0.1)
    cap.release()
    if frame is None:
        raise RuntimeError("wrist camera no frame (exposure?)")
    return frame


def read_ticks(sms, packet, port):
    ticks = {}
    for sid in IDS_ALL:
        pos, res = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
        if res != sms.COMM_SUCCESS:
            raise RuntimeError(f"read sid {sid} failed")
        ticks[sid] = int(pos)
    return ticks


def write_goal(sms, packet, port, sid, tick):
    packet.write2ByteTxRx(port, sid, REG_GOAL_POS, int(np.clip(tick, 512, 3584)))


def ticks_to_q(ticks, calib, g_closed, g_open):
    q = np.zeros(6)
    idx = {name: i for i, name in enumerate(JOINTS)}
    for sid in IDS_ALL:
        c = calib[str(sid)]
        name = JOINTS[int(c["joint"])]
        if sid == 6:
            frac = (ticks[sid] - g_closed) / (g_open - g_closed)
            q[idx[name]] = max(0.0, min(1.0, frac)) * 1.74533
        else:
            q[idx[name]] = c["sign"] * (ticks[sid] - c["offset"]) * RAD_PER_TICK
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="no serial: capture only")
    ap.add_argument("--port", default=PORT)
    args = ap.parse_args()

    intr = json.loads(INTR.read_text(encoding="utf-8"))
    K = np.array([[intr["fx"], 0, intr["cx"]],
                  [0, intr["fy"], intr["cy"]],
                  [0, 0, 1]], dtype=np.float64)
    dist = np.array(intr["dist_coeffs"], dtype=np.float64)

    calib = load_calib()
    g_closed, g_open = 1838, 3584

    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)

    def read_retry(port, packet, tries=5):
        last = None
        for _ in range(tries):
            try:
                return read_present(port, packet)
            except Exception as e:  # COMM_RX_TIMEOUT etc — retry
                last = e
                time.sleep(0.12)
        raise last

    def wait_home(port, packet, ticks_goal, tol=40, timeout=6.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                got = read_retry(port, packet)
            except Exception:
                time.sleep(0.2)
                continue
            if all(abs(got[sid] - ticks_goal[sid - 1]) <= tol
                   for sid in range(1, 6)):
                return True
            time.sleep(0.15)
        return False

    if not args.dry:
        port, packet = open_chain(args.port)
        print(f"serial open {args.port}", flush=True)
        for sid in range(1, 6):
            packet.write2ByteTxRx(port, sid, REG_GOAL_POS, HOME[sid - 1])
        ok = wait_home(port, packet, HOME, timeout=8.0)
        print("homed" if ok else "WARN not fully home, continuing", flush=True)
        args._port, args._packet = port, packet

    R_gt_list, t_gt_list = [], []
    R_tc_list, t_tc_list = [], []
    used_poses = []

    for pi, pose in enumerate(POSES):
        if not args.dry:
            port, packet = args._port, args._packet
            for sid in range(1, 6):
                packet.write2ByteTxRx(port, sid, REG_GOAL_POS,
                                      int(np.clip(pose[sid - 1], 512, 3584)))
            wait_home(port, packet, pose, tol=30, timeout=4.0)
            ticks = read_retry(port, packet)
        else:
            ticks = {i + 1: pose[i] for i in range(6)}

        R_wg, t_wg = tcp_transform(m, d, ticks, calib, g_closed, g_open)
        frame = grab_wrist()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        det = detect_target(gray, K, dist)
        if det is None:
            print(f"pose {pi}: id14 not visible, skip", flush=True)
            continue
        R_ct, t_ct, margin = det
        R_gt_list.append(R_wg)
        t_gt_list.append(t_wg)
        R_tc_list.append(R_ct)
        t_tc_list.append(t_ct)
        used_poses.append(pose)
        print(f"pose {pi}: ok margin={margin:.0f} tcp={np.round(t_wg, 3).tolist()} "
              f"tag_cam={np.round(t_ct, 3).tolist()}", flush=True)

    n = len(R_gt_list)
    print(f"usable poses: {n}", flush=True)
    if n < 4:
        print("need >=4 poses with id14 visible — keep the sheet in view")
        if not args.dry:
            for sid in range(1, 6):
                args._packet.write2ByteTxRx(args._port, sid, REG_GOAL_POS,
                                            HOME[sid - 1])
        return 1

    # OpenCV 5 removed calibrateHandEye: solve the constancy
    # T_world_target = T_wg @ X @ T_ct (X = T_gripper_cam, Y = T_world_target)
    # with 12-param least squares (scipy).
    from scipy.optimize import least_squares

    def Rvec2R(v):
        r = np.linalg.norm(v)
        if r < 1e-12:
            return np.eye(3)
        k = v / r
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(r) * K + (1 - np.cos(r)) * (K @ K)

    def R2rvec(R):
        return cv2.Rodrigues(R)[0].ravel()

    Tg_list = []
    for Rg, tg in zip(R_gt_list, t_gt_list):
        T = np.eye(4); T[:3, :3] = Rg; T[:3, 3] = tg
        Tg_list.append(T)
    Tc_list = []
    for Rc, tc in zip(R_tc_list, t_tc_list):
        T = np.eye(4); T[:3, :3] = Rc; T[:3, 3] = tc
        Tc_list.append(T)

    def resid(x):
        X = np.eye(4); X[:3, :3] = Rvec2R(x[:3]); X[:3, 3] = x[3:6]
        Y = np.eye(4); Y[:3, :3] = Rvec2R(x[6:9]); Y[:3, 3] = x[9:12]
        out = []
        for Tg, Tc in zip(Tg_list, Tc_list):
            P = Tg @ X @ Tc
            out.extend((P[:3, 3] - Y[:3, 3]).tolist())
            out.extend((R2rvec(Y[:3, :3].T @ P[:3, :3])).tolist())
        return out

    X0 = np.linalg.inv(Tg_list[0]) @ Tc_list[0]  # rough seed
    x0 = np.zeros(12)
    x0[:6] = np.concatenate([R2rvec(X0[:3, :3]), X0[:3, 3]])
    Y0 = Tg_list[0] @ np.eye(4) @ Tc_list[0]
    x0[6:12] = np.concatenate([R2rvec(Y0[:3, :3]), Y0[:3, 3]])
    res = least_squares(resid, x0, method="lm", max_nfev=2000)
    x = res.x
    R_c2g = Rvec2R(x[:3])
    t_c2g = x[3:6]
    print(f"hand-eye solved: cost={res.cost:.6f} nfev={res.nfev}")

    # consistency: T_world_target should be constant across poses
    T_wt = []
    for Rg, tg, Rc, tc in zip(R_gt_list, t_gt_list, R_tc_list, t_tc_list):
        R = Rg @ R_c2g @ Rc
        t = Rg @ (R_c2g @ tc) + tg
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        T_wt.append(T)
    ts = np.array([T[:3, 3] for T in T_wt])
    spread = float(np.linalg.norm(ts - ts.mean(axis=0), axis=1).max())
    R0 = T_wt[0][:3, :3]
    rot_errs = [
        float(np.degrees(np.linalg.norm(cv2.Rodrigues(R0.T @ T[:3, :3])[0])))
        for T in T_wt
    ]
    print(f"target position spread (max mm): {spread * 1000:.1f}")
    print(f"target rotation spread (max deg): {max(rot_errs):.2f}")

    T_gc = np.eye(4)
    T_gc[:3, :3] = R_c2g
    T_gc[:3, 3] = t_c2g
    out = {
        "T_gripper_cam": T_gc.tolist(),
        "cam_frame": "gripper_link (model world FK)",
        "target": "id14 table tag, border 0.0176 m",
        "poses_used": n,
        "position_spread_mm": spread * 1000,
        "rotation_spread_deg": max(rot_errs),
        "intrinsics": str(INTR),
        "date": "2026-11-30",
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", OUT)
    print("T_gripper_cam=\n", np.round(T_gc, 4))

    if not args.dry:
        for sid in range(1, 6):
            args._packet.write2ByteTxRx(args._port, sid, REG_GOAL_POS,
                                        HOME[sid - 1])
        print("returned home")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
