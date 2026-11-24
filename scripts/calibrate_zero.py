"""Zero-pose calibration for the SO-101 mirror (READ-ONLY).

Hold the FOLLOWER (COM3) at the MuJoCo home pose (= sim startup pose, q=0):
  - arm stretched FORWARD horizontal (zombie pose), NOT straight up
  - fingers level, jaw opens left-right, gripper fully closed
Torque stays OFF - just hold it in place.
Samples raw ticks and prints the proposed offsets. Does NOT write
servo_calib.json (the table gets confirmed first).

Usage (cmd):
  cd /d D:\\sim2sim-soarm101 && set "PYTHONUTF8=1" && D:\\Miniconda3\\python.exe scripts\\calibrate_zero.py
"""
import json
import time
from datetime import datetime
from pathlib import Path

import scservo_sdk as sms

PORT, BAUD = "COM3", 1_000_000
REG_PRESENT_POS = 56
CALIB_PATH = "D:/sim2sim-soarm101/assets/servo_calib.json"
REPORT_DIR = Path("D:/sim2sim-soarm101/data/manual_calib")
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
         "wrist_flex", "wrist_roll", "gripper"]

with open(CALIB_PATH, encoding="utf-8") as f:
    calib = json.load(f)

port = sms.PortHandler(PORT)
packet = sms.PacketHandler(0)
assert port.openPort() and port.setBaudRate(BAUD), "serial open failed"

print(f"Home pose = arm straight up, all joints straight, gripper closed. ({PORT}, torque OFF)")
print("Hold the arm at the home pose.")
for remaining in range(10, 0, -1):
    print(f"  sampling in {remaining}s... hold the pose", flush=True)
    time.sleep(1)
print("  sampling now - keep holding", flush=True)

samples = {sid: [] for sid in calib}
for _ in range(3):
    for sid in calib:
        pos, result, _ = packet.read2ByteTxRx(port, int(sid), REG_PRESENT_POS)
        if result == sms.COMM_SUCCESS:
            samples[sid].append(pos)
    time.sleep(0.2)
port.closePort()

print("\nid  joint          zero_tick  old_offset")
proposed = {}
for sid in sorted(calib, key=int):
    vals = samples[sid]
    assert vals, f"servo id{sid} read failed - check wiring/id"
    offset = round(sum(vals) / len(vals))
    proposed[sid] = offset
    j = int(calib[sid]["joint"])
    print(f"{sid:>2}  {NAMES[j]:13s} {offset:8d}  {calib[sid]['offset']:9d}")

REPORT_DIR.mkdir(parents=True, exist_ok=True)
report = REPORT_DIR / f"zero_pose_{datetime.now():%Y%m%d_%H%M%S}.json"
report.write_text(
    json.dumps({"proposed_offset": proposed, "samples": samples}, indent=2),
    encoding="utf-8")
print(f"\nreport -> {report}")
print("servo_calib.json NOT written - confirm the table first.")
