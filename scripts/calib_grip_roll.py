"""Grip + wrist_roll re-calibration (READ-ONLY).

Fixes the two joints still mismatched in the MuJoCo mirror after the zero-pose
update:
  - wrist_roll: re-sampled at the zero pose (fingers EXACTLY level)
  - gripper: two-point ticks (fully closed / fully open) for BOTH arms,
    replacing the stale-frame endpoints in gripper_calib.json and the
    hardcoded GRIPPER_CLOSED/GRIPPER_OPEN in align_cam.py

Four steps, each: pose by hand -> Enter -> 5s hold -> auto-sample.
Torque stays OFF. Writes nothing.

  cd /d D:\\sim2sim-soarm101 && set "PYTHONUTF8=1" && D:\\Miniconda3\\python.exe scripts\\calib_grip_roll.py
"""
import json
import time
from datetime import datetime
from pathlib import Path

import scservo_sdk as sms

BAUD = 1_000_000
REG_PRESENT_POS = 56
PORTS = {"follower": "COM3", "leader": "COM4"}
GRIP_ID = 6
ROLL_ID = 5
GCAL_PATH = "D:/sim2sim-soarm101/assets/gripper_calib.json"
SCALIB_PATH = "D:/sim2sim-soarm101/assets/servo_calib.json"
REPORT_DIR = Path("D:/sim2sim-soarm101/data/manual_calib")

STEPS = [
    ("follower", "零位姿势(臂竖直伸直, 手指水平朝前, 完全水平) + 夹爪闭紧", "all"),
    ("follower", "臂保持不动, 只把夹爪张到最大", "grip"),
    ("leader", "主臂夹爪捏到最紧", "grip"),
    ("leader", "主臂夹爪张到最大", "grip"),
]


def sample(port, packet, sids, n=3):
    out = {sid: [] for sid in sids}
    for _ in range(n):
        for sid in sids:
            pos, result, _ = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
            if result == sms.COMM_SUCCESS:
                out[sid].append(pos)
        time.sleep(0.2)
    return {sid: round(sum(v) / len(v)) if v else None for sid, v in out.items()}


def main():
    chains = {}
    for tag, name in PORTS.items():
        port = sms.PortHandler(name)
        assert port.openPort() and port.setBaudRate(BAUD), f"cannot open {name}"
        chains[tag] = (port, sms.PacketHandler(0))

    results = {}
    try:
        for i, (tag, desc, mode) in enumerate(STEPS, 1):
            input(f"\n[{i}/{len(STEPS)}] {tag}: {desc}\n  摆好回车> ")
            print("  holding 5s...", flush=True)
            time.sleep(5)
            port, packet = chains[tag]
            sids = list(range(1, 7)) if mode == "all" else [GRIP_ID]
            vals = sample(port, packet, sids)
            results[f"step{i}_{tag}"] = vals
            print("  ", {k: v for k, v in vals.items()})
    finally:
        for port, _ in chains.values():
            port.closePort()

    gcal = json.loads(Path(GCAL_PATH).read_text(encoding="utf-8"))
    scalib = json.loads(Path(SCALIB_PATH).read_text(encoding="utf-8"))
    f_all, f_open = results["step1_follower"], results["step2_follower"]
    l_close, l_open = results["step3_leader"], results["step4_leader"]

    print("\n== 汇总 ==")
    print(f"wrist_roll  零位tick={f_all[ROLL_ID]}  "
          f"当前offset={scalib[str(ROLL_ID)]['offset']}  sign={scalib[str(ROLL_ID)]['sign']}")
    for tag, c, o in (("COM3", f_all[GRIP_ID], f_open[GRIP_ID]),
                      ("COM4", l_close[GRIP_ID], l_open[GRIP_ID])):
        g = gcal[tag]
        print(f"gripper {tag}  closed={c} (旧{g['closed_ticks']})  "
              f"open={o} (旧{g['open_ticks']})")
    print(f"\nfollower 零位全套: {f_all}")

    report = REPORT_DIR / f"grip_roll_{datetime.now():%Y%m%d_%H%M%S}.json"
    report.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nreport -> {report}")
    print("NOTHING written to calib files - paste the summary table first.")


if __name__ == "__main__":
    main()
