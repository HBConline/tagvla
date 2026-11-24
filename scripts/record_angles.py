"""Read-only pose recorder for MANUAL calibration. You hand-pose the arm(s);
type a label and press Enter; the current ticks of BOTH arms are logged.

SAFETY: this script never writes to any servo register. Torque state is not
touched. It only reads REG_PRESENT_POS (56).

  set "PYTHONUTF8=1" && D:/Miniconda3/python.exe scripts/record_angles.py
  set "PYTHONUTF8=1" && D:/Miniconda3/python.exe scripts/record_angles.py --arm leader

Flow (2026-11-02: motor-pressed auto calibration rejected as too dangerous;
user hand-poses, we record):
  1. bend the arm by hand to the target (e.g. one joint pressed to its limit)
  2. type a label like "pan左极限" and Enter  (all 6 ticks of both arms saved)
  3. repeat; empty Enter = finish -> JSON saved + summary table printed

Offsets are computed offline from snapshots:
  rad = sign*(t-offset)*RAD_PER_TICK  ->  offset = t - sign*rad/RAD_PER_TICK
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import scservo_sdk as sms

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "manual_calib"
LEADER, FOLLOWER, BAUD = "COM4", "COM3", 1_000_000
REG_PRESENT_POS = 56
IDS = list(range(1, 7))
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
         "wrist_flex", "wrist_roll", "gripper"]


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
        out[sid] = int(r[0]) if r[1] == sms.COMM_SUCCESS else None
    return out


def fmt(ticks):
    return " ".join(f"{(-1 if ticks[sid] is None else ticks[sid]):5d}"
                    for sid in IDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["both", "leader", "follower"],
                    default="both")
    args = ap.parse_args()

    arms = []
    if args.arm in ("both", "leader"):
        arms.append(("leader", LEADER))
    if args.arm in ("both", "follower"):
        arms.append(("follower", FOLLOWER))
    chains = {tag: open_chain(name) for tag, name in arms}

    print("只读记录: 不发指令, 不碰扭矩。臂摆稳再记。")
    print("摆好姿势 -> 输入标签 -> 回车。空回车 = 结束。")
    records = []
    try:
        while True:
            try:
                label = input(f"[{len(records) + 1}] 姿势标签: ").strip()
            except EOFError:
                break
            if not label:
                break
            snap = {"label": label,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            for tag, (port, packet) in chains.items():
                snap[tag] = read_all(port, packet)
            records.append(snap)
            for tag, _ in arms:
                print(f"  {tag}[{fmt(snap[tag])}]", flush=True)
    except KeyboardInterrupt:
        print("\n中断, 保存已有记录")
    finally:
        for port, _ in chains.values():
            port.closePort()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"record_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False),
                    encoding="utf-8")

    print(f"\n=== 快照 {len(records)} 条 -> {path} ===")
    head = "标签".ljust(14) + " ".join(f"{n[:5]:>5s}" for n in NAMES)
    for tag, _ in arms:
        print(f"-- {tag} --")
        print(head)
        for rec in records:
            print(f"{rec['label'][:12].ljust(14)}{fmt(rec[tag])}")
    if not records:
        print("没有记录。")


if __name__ == "__main__":
    main()
