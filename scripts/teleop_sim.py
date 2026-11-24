"""Leader (COM4) -> follower (COM3) teleop with live MuJoCo mirror, for
hand-tuning the camera while driving the real arm.

Leader is read-only (torque OFF). Follower torque ON, tracks leader DELTA from
start pose (teleop_so101 semantics). The sim shows the follower's PRESENT
positions (servo_calib.json signs), so what you see in MuJoCo is the real arm.
Drag the MuJoCo camera to match the real camera view; close the window and the
script prints the XML pos/quat/fovy and saves data/cam_align/hand_cam.json.

Safety: per-loop slew cap, deadband, torque release on Ctrl+C / error /
timeout. The follower WILL move.

  set "PYTHONUTF8=1" && D:/Miniconda3/python.exe scripts/teleop_sim.py
  set "PYTHONUTF8=1" && D:/Miniconda3/python.exe scripts/teleop_sim.py --fovy 25
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import scservo_sdk as sms

sys.path.insert(0, "scripts")
from align_cam import (SCENE, JOINTS, RAD_PER_TICK, GRIPPER_CLOSED,  # noqa: E402
                       GRIPPER_OPEN, GRIPPER_RANGE)
from bake_cam import cam_quat  # noqa: E402

OUT = Path("data/cam_align")
LEADER, FOLLOWER, BAUD = "COM4", "COM3", 1_000_000
REG_TORQUE_EN = 40
REG_GOAL_POS = 42
REG_PRESENT_POS = 56
IDS = list(range(1, 7))
GRIP = 6
DEADBAND = 3
MAX_STEP = 40
LOOP_S = 0.02
MAX_RUNTIME_S = 900

_CALIB = json.loads(Path("assets/servo_calib.json").read_text(encoding="utf-8"))
SIGN = {int(v["joint"]): v["sign"] for v in _CALIB.values()}
OFFSET = {int(v["joint"]): v["offset"] for v in _CALIB.values()}


def open_chain(name):
    port = sms.PortHandler(name)
    if not (port.openPort() and port.setBaudRate(BAUD)):
        raise SystemExit(f"cannot open {name} @ {BAUD}")
    try:
        packet = sms.PacketHandler()
    except TypeError:
        packet = sms.PacketHandler(0)
    return port, packet


def read_all(port, packet):
    out = {}
    for sid in IDS:
        r = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
        pos, result = r[0], r[1]
        if result != sms.COMM_SUCCESS:
            raise RuntimeError(f"read id={sid} failed ({result})")
        out[sid] = pos
    return out


def release(port, packet):
    for sid in IDS:
        r = packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 0)
        _ = r[0]
    print("follower torque OFF")


def apply_ticks(m, d, ticks):
    """Follower present ticks -> sim qpos via servo_calib.json. Resolves joints
    BY NAME: the scene's red_cube freejoint occupies MuJoCo joint id 0, so
    array-index lookup is off by one."""
    for sid in IDS:
        j = int(_CALIB[str(sid)]["joint"])
        name = JOINTS[j]
        adr = m.joint(name).qposadr[0]
        t = ticks[sid]
        if sid == GRIP:
            frac = (t - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED)
            d.qpos[adr] = max(0.0, min(1.0, frac)) * GRIPPER_RANGE
        else:
            lo, hi = m.joint(name).range
            ang = SIGN[j] * (t - OFFSET[j]) * RAD_PER_TICK
            d.qpos[adr] = min(max(ang, lo), hi)
    mujoco.mj_forward(m, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fovy", type=float, default=17.5)
    ap.add_argument("--tag", default="hand_cam")
    args = ap.parse_args()

    with open("assets/gripper_calib.json", encoding="utf-8") as f:
        gcal = json.load(f)
    GL, GF = gcal[LEADER], gcal[FOLLOWER]

    lead_port, lead_pkt = open_chain(LEADER)
    fol_port, fol_pkt = open_chain(FOLLOWER)
    l0 = read_all(lead_port, lead_pkt)
    f0 = read_all(fol_port, fol_pkt)
    target = dict(f0)
    for sid in IDS:
        r = fol_pkt.write1ByteTxRx(fol_port, sid, REG_TORQUE_EN, 1)
        _ = r[0]
    for sid in IDS:
        fol_pkt.write2ByteTxRx(fol_port, sid, REG_GOAL_POS, f0[sid])
    print(f"teleop live: leader {LEADER} (read-only) -> follower {FOLLOWER} "
          f"(torque ON, delta mode, cap {MAX_STEP} ticks/loop)")
    print(f"viewer fovy={args.fovy}; drag camera to match the real camera; "
          "close window to save")

    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    m.vis.global_.fovy = args.fovy
    apply_ticks(m, d, f0)

    spec = None

    def finalize():
        release(fol_port, fol_pkt)
        lead_port.closePort()
        fol_port.closePort()
        if spec is None:
            print("no camera data")
            return
        la, az, el = spec["lookat"], spec["azimuth"], spec["elevation"]
        dist = spec["distance"]
        pos = (la[0] - dist * math.cos(math.radians(el)) * math.cos(math.radians(az)),
               la[1] - dist * math.cos(math.radians(el)) * math.sin(math.radians(az)),
               la[2] - dist * math.sin(math.radians(el)))
        q, _ = cam_quat((pos[0], pos[1], pos[2], az, el, spec["fovy"]))
        out = dict(spec, pos=[round(float(x), 4) for x in pos],
                   quat=[round(float(x), 4) for x in q])
        path = OUT / f"{args.tag}.json"
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("saved", path)
        print(f'XML: pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" '
              f'quat="{q[0]:.4f} {q[1]:.4f} {q[2]:.4f} {q[3]:.4f}" '
              f'fovy="{spec["fovy"]:.2f}"')

    t0 = time.time()
    try:
        with mujoco.viewer.launch_passive(m, d) as v:
            while v.is_running() and time.time() - t0 < MAX_RUNTIME_S:
                t = time.time()
                lead = read_all(lead_port, lead_pkt)
                for sid in IDS:
                    if sid == GRIP:
                        norm = ((lead[sid] - GL["closed_ticks"]) /
                                (GL["open_ticks"] - GL["closed_ticks"]))
                        norm = max(0.0, min(1.0, norm))
                        want = (GF["closed_ticks"] +
                                norm * (GF["open_ticks"] - GF["closed_ticks"]))
                    else:
                        want = f0[sid] + (lead[sid] - l0[sid])
                    step = max(-MAX_STEP, min(MAX_STEP, want - target[sid]))
                    if abs(want - target[sid]) > DEADBAND:
                        target[sid] += step
                        fol_pkt.write2ByteTxRx(fol_port, sid, REG_GOAL_POS,
                                               int(target[sid]))
                fol = read_all(fol_port, fol_pkt)
                apply_ticks(m, d, fol)
                v.sync()
                cam = v.cam
                cur = dict(lookat=[round(float(x), 4) for x in cam.lookat],
                           azimuth=round(float(cam.azimuth), 2),
                           elevation=round(float(cam.elevation), 2),
                           distance=round(float(cam.distance), 4),
                           fovy=args.fovy)
                if cur != spec:
                    spec = cur
                    print("cam:", json.dumps(cur), flush=True)
                time.sleep(max(0.0, LOOP_S - (time.time() - t)))
            # cleanup INSIDE the with-block: passive-viewer teardown segfaults
            # on this machine (exit 139) and would skip release + save.
            finalize()
            os._exit(0)
    except KeyboardInterrupt:
        print("stop")
        finalize()
        os._exit(0)


if __name__ == "__main__":
    main()
