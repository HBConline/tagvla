"""Stage 1 — look, don't grab: locate the table object in the BASE frame.

wrist cam (idx0) detects id14 on the object, PnP with wrist intrinsics,
compose with hand-eye T_gripper_cam and FK(q) -> T_world_tag. Prints the
object position so the operator can sanity-check before any grasp attempt.

  .venv/Scripts/python scripts/real_look.py --port COM3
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
    BAUD, IDS_ALL, JOINTS, PORT, REG_GOAL_POS, RAD_PER_TICK,
    apply_ticks, load_calib, open_chain, read_present,
)

SCENE = ROOT / "assets" / "so101_mesh" / "so101_scene.xml"
CAM_INTR = Path(r"C:\Users\HBC\Desktop\work\cam\cam0_wrist_intrinsics.json")
HAND_EYE = Path(r"C:\Users\HBC\Desktop\work\cam\hand_eye.json")
HOME = [2031, 2068, 2192, 2102, 2071, 1838]
OBJ_ID = 14
OBJ_BORDER = 0.022 * 0.8
BOX_ID = 12
BOX_BORDER = 0.08 * 0.8
GRIP_CLOSED, GRIP_OPEN_T = 2057, 3477  # gripper_calib.json COM3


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
        raise RuntimeError("wrist camera no frame")
    return frame


def pnp_tag(gray, tag_id, border, K, dist):
    from apriltag_pose import (
        _get_detector, detect_faces, tag_object_points,
    )
    for d in detect_faces(gray, _get_detector()):
        if d.tag_id != tag_id:
            continue
        objp = tag_object_points(border).astype(np.float32)
        imgp = d.corners.astype(np.float32)
        for shift in range(4):
            obj = np.roll(objp, shift, axis=0)
            ok, rvec, tvec = cv2.solvePnP(
                obj, imgp, K, dist,
                flags=(cv2.SOLVEPNP_IPPE_SQUARE if shift == 0
                       else cv2.SOLVEPNP_ITERATIVE))
            if ok and 0.03 < float(np.asarray(tvec).ravel()[2]) < 8.0:
                R, _ = cv2.Rodrigues(rvec)
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = tvec.ravel()
                return T, float(d.decision_margin)
    return None, None


def read_retry(port, packet, tries=5):
    last = None
    for _ in range(tries):
        try:
            return read_present(port, packet)
        except Exception as e:
            last = e
            time.sleep(0.12)
    raise last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=PORT)
    ap.add_argument("--skip-home", action="store_true")
    args = ap.parse_args()

    intr = json.loads(CAM_INTR.read_text(encoding="utf-8"))
    K = np.array([[intr["fx"], 0, intr["cx"]],
                  [0, intr["fy"], intr["cy"]],
                  [0, 0, 1]], dtype=np.float64)
    dist = np.array(intr["dist_coeffs"], dtype=np.float64)
    T_gc = np.array(json.loads(HAND_EYE.read_text(encoding="utf-8"))
                    ["T_gripper_cam"], dtype=np.float64)

    calib = load_calib()
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)

    port, packet = open_chain(args.port)
    print(f"serial {args.port}", flush=True)

    if not args.skip_home:
        for sid in range(1, 6):
            packet.write2ByteTxRx(port, sid, REG_GOAL_POS, HOME[sid - 1])
        t0 = time.time()
        while time.time() - t0 < 8:
            try:
                got = read_retry(port, packet)
                if all(abs(got[s] - HOME[s - 1]) <= 40 for s in range(1, 6)):
                    break
            except Exception:
                pass
            time.sleep(0.15)
        print("at home", flush=True)

    ticks = read_retry(port, packet)
    print("ticks:", [ticks[s] for s in IDS_ALL], flush=True)

    # FK: real ticks -> gripper_link pose in model world
    apply_ticks(m, d, ticks, calib, GRIP_CLOSED, GRIP_OPEN_T)
    mujoco.mj_forward(m, d)
    bid = m.body("gripper_link").id
    T_wg = np.eye(4)
    T_wg[:3, :3] = d.xmat[bid].reshape(3, 3)
    T_wg[:3, 3] = d.xpos[bid]
    print("TCP(world):", np.round(T_wg[:3, 3], 3).tolist(), flush=True)

    frame = grab_wrist()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    for label, tid, border in (("OBJECT", OBJ_ID, OBJ_BORDER),
                               ("BOX", BOX_ID, BOX_BORDER)):
        T_ct, margin = pnp_tag(gray, tid, border, K, dist)
        if T_ct is None:
            print(f"{label} id={tid}: not visible", flush=True)
            continue
        T_wt = T_wg @ T_gc @ T_ct
        pos = T_wt[:3, 3]
        # tag z-axis (normal) in world
        z_ax = T_wt[:3, 2]
        print(f"{label} id={tid} margin={margin:.0f} "
              f"pos_world=({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:+.3f}) m "
              f"z_axis=({z_ax[0]:+.2f},{z_ax[1]:+.2f},{z_ax[2]:+.2f})",
              flush=True)

    # leave arm where it is (look only)
    port.closePort()
    print("done (arm left in place)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
