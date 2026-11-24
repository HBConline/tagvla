"""Teleop + demonstration recorder for SO-101 -> LeRobot dataset (ACT training).

Architecture matters here: the control loop is serial-only at 50 Hz (the exact
smoothness of teleop_so101.py v2), cameras run in their own thread, and the
25 Hz recorder samples the latest camera frames plus a follower-state read on
its own ticks. Camera work inside the control loop overruns the step budget
and the follower buzzes -- that is why this file is split.

Controls: SPACE toggles episode recording, ESC quits (follower torque off).

Per recorded frame:
  observation.state  follower joint positions (rad, tick-2048 scale)
  action             follower goal positions written this step (rad)
  observation.images.top / .wrist  640x480 RGB

Dataset: LeRobot format under data/so101_pick_<timestamp>.
"""
import json
import math
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import msvcrt
import numpy as np
import scservo_sdk as sms
from pygrabber.dshow_graph import FilterGraph

from lerobot.datasets.lerobot_dataset import LeRobotDataset

# ── hardware ────────────────────────────────────────────────────────────
LEADER, FOLLOWER, BAUD = "COM4", "COM3", 1_000_000
REG_TORQUE_EN, REG_GOAL_POS, REG_PRESENT_POS = 40, 42, 56
IDS = list(range(1, 7))
GRIP = 6
JOINTS = {1: (1, 0), 2: (1, 0), 3: (1, 0), 4: (1, 0), 5: (1, 0), 6: (1, 0)}
CALIB = "D:/sim2sim-soarm101/assets/gripper_calib.json"

CAM_TOP_NAME = "Web  Camera"      # 俯瞰
CAM_WRIST_NAME = "DSJ-2062-309"   # 腕部
CAM_W, CAM_H = 640, 480

# ── motion (keep identical to teleop v2 feel) ───────────────────────────
DEADBAND, MAX_STEP = 3, 40
CTRL_HZ = 50.0
RECORD_FPS = 25                    # dataset fps; record every other control tick
TASK = "pick up the cube and move it"
DATA_ROOT = Path("D:/sim2sim-soarm101/data")
RAD_PER_TICK = 2 * math.pi / 4096


def open_chain(port_name):
    port = sms.PortHandler(port_name)
    if not (port.openPort() and port.setBaudRate(BAUD)):
        raise SystemExit(f"cannot open {port_name} @ {BAUD}")
    try:
        packet = sms.PacketHandler()
    except TypeError:
        packet = sms.PacketHandler(0)
    return port, packet


def read_all(port, packet):
    out = {}
    for sid in IDS:
        pos, result, _ = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
        if result != sms.COMM_SUCCESS:
            raise RuntimeError(f"read id={sid} failed ({result})")
        out[sid] = pos
    return out


def cam_index(name):
    devices = FilterGraph().get_input_devices()
    for i, n in enumerate(devices):
        if n == name:
            return i
    raise SystemExit(f"camera {name!r} not found; have: {devices}")


class CamThread(threading.Thread):
    """Owns both captures; publishes latest RGB frames for the recorder."""

    def __init__(self):
        super().__init__(daemon=True)
        self.caps = {}
        for key, name in (("top", CAM_TOP_NAME), ("wrist", CAM_WRIST_NAME)):
            cap = cv2.VideoCapture(cam_index(name), cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            assert cap.isOpened(), f"cannot open {name}"
            self.caps[key] = cap
        self.frames = {}
        self.running = True

    def run(self):
        while self.running:
            for key, cap in self.caps.items():
                ok, img = cap.read()
                if ok:
                    self.frames[key] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            time.sleep(0.005)

    def stop(self):
        self.running = False
        for cap in self.caps.values():
            cap.release()


def ticks_to_rad(t):
    return (t - 2048) * RAD_PER_TICK


def main():
    with open(CALIB, encoding="utf-8") as f:
        _cal = json.load(f)
    GL, GF = _cal[LEADER], _cal[FOLLOWER]

    lead_port, lead_pkt = open_chain(LEADER)
    fol_port, fol_pkt = open_chain(FOLLOWER)
    cams = CamThread()
    cams.start()

    l0 = read_all(lead_port, lead_pkt)
    f0 = read_all(fol_port, fol_pkt)
    target = dict(f0)
    for sid in IDS:
        fol_pkt.write1ByteTxRx(fol_port, sid, REG_TORQUE_EN, 1)
        fol_pkt.write2ByteTxRx(fol_port, sid, REG_GOAL_POS, f0[sid])

    root = DATA_ROOT / f"so101_pick_{datetime.now():%Y%m%d_%H%M%S}"
    features = {
        "observation.images.top": {"dtype": "video", "shape": (CAM_H, CAM_W, 3),
                                   "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (CAM_H, CAM_W, 3),
                                     "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (6,),
                              "names": ["shoulder_pan", "shoulder_lift", "elbow_flex",
                                        "wrist_flex", "wrist_roll", "gripper"]},
        "action": {"dtype": "float32", "shape": (6,),
                   "names": ["shoulder_pan", "shoulder_lift", "elbow_flex",
                             "wrist_flex", "wrist_roll", "gripper"]},
    }
    dataset = LeRobotDataset.create(
        repo_id=f"so101_pick_{datetime.now():%Y%m%d_%H%M%S}",
        fps=RECORD_FPS, features=features, root=root, robot_type="so101",
    )
    print(f"dataset -> {root}")
    print("SPACE = 开始/结束一段示教   ESC = 退出并卸力矩")

    recording = False
    episode = 0
    frame_index = 0
    ctrl_dt = 1.0 / CTRL_HZ
    every_nth = int(round(CTRL_HZ / RECORD_FPS))   # record 1 of every 2 ticks
    tick = 0
    try:
        while True:
            t0 = time.time()
            if msvcrt.kbhit():
                key = msvcrt.getwch()
                if key == "\x1b":
                    if recording and frame_index > 0:
                        dataset.save_episode()
                        print(f"[ep {episode}] saved on exit ({frame_index} frames)")
                    break
                if key == " ":
                    if not recording:
                        recording, frame_index = True, 0
                        print(f"[ep {episode}] recording...")
                    else:
                        recording = False
                        if frame_index > 0:
                            dataset.save_episode()
                            print(f"[ep {episode}] saved ({frame_index} frames)")
                            episode += 1
                        else:
                            print("empty episode discarded")

            # ── control: serial only, same feel as teleop v2 ────────────
            lead = read_all(lead_port, lead_pkt)
            for sid in IDS:
                if sid == GRIP:
                    norm = (lead[sid] - GL["closed_ticks"]) / (GL["open_ticks"] - GL["closed_ticks"])
                    norm = max(0.0, min(1.0, norm))
                    want = GF["closed_ticks"] + norm * (GF["open_ticks"] - GF["closed_ticks"])
                else:
                    sign, off = JOINTS[sid]
                    want = f0[sid] + sign * (lead[sid] - l0[sid]) + off
                step = max(-MAX_STEP, min(MAX_STEP, want - target[sid]))
                if abs(want - target[sid]) > DEADBAND:
                    target[sid] += step
                    fol_pkt.write2ByteTxRx(fol_port, sid, REG_GOAL_POS, int(target[sid]))

            # ── record tick: sample latest frames + follower state ──────
            tick += 1
            if recording and tick % every_nth == 0:
                state = read_all(fol_port, fol_pkt)
                top, wrist = cams.frames.get("top"), cams.frames.get("wrist")
                if top is not None and wrist is not None:
                    dataset.add_frame({
                        "task": TASK,
                        "observation.images.top": top,
                        "observation.images.wrist": wrist,
                        "observation.state": np.array(
                            [ticks_to_rad(state[s]) for s in IDS], dtype=np.float32),
                        "action": np.array(
                            [ticks_to_rad(target[s]) for s in IDS], dtype=np.float32),
                    })
                    frame_index += 1

            time.sleep(max(0.0, ctrl_dt - (time.time() - t0)))
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        cams.stop()
        for sid in IDS:
            fol_pkt.write1ByteTxRx(fol_port, sid, REG_TORQUE_EN, 0)
        print("follower torque OFF")
        lead_port.closePort()
        fol_port.closePort()
    print(f"done: {episode} episodes -> {root}")


if __name__ == "__main__":
    main()
