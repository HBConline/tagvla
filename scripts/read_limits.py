"""Read-only: each servo's Min/Max Angle Limit registers + model joint range.

STS3215 regs: 9 = Min Angle Limit (2B), 11 = Max Angle Limit (2B), ticks
0-4095 = 0-360 deg. Never writes; same safety bar as record_angles.py.

  cd /d D:\\sim2sim-soarm101 && set "PYTHONUTF8=1" && D:\\Miniconda3\\python.exe scripts\\read_limits.py
"""
import sys
from pathlib import Path

import scservo_sdk as sms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_angles import (BAUD, IDS, LEADER, FOLLOWER, NAMES,
                           open_chain, REG_PRESENT_POS)

REG_MIN_ANGLE, REG_MAX_ANGLE = 9, 11
TICKS_PER_REV = 4096.0

# model joint ranges from so101_scene.xml (rad) -- the target angles the
# hand-bent hard limits should match
MODEL_RANGE = {
    "shoulder_pan": (-1.91986, 1.91986),
    "shoulder_lift": (-1.74533, 1.74533),
    "elbow_flex": (-1.69, 1.69),
    "wrist_flex": (-1.65806, 1.65806),
    "wrist_roll": (-2.74385, 2.84121),
    "gripper": (0.0, 1.74533),
}


def deg(t):
    return t * 360.0 / TICKS_PER_REV


def main():
    for tag, portname in (("leader", LEADER), ("follower", FOLLOWER)):
        try:
            port, packet = open_chain(portname)
        except SystemExit as e:
            print(f"{tag}: {e}")
            continue
        print(f"\n== {tag} ({portname}) ==")
        head = ("关节".ljust(13) + "  id  现值  min_tick  max_tick   "
                "min_deg   max_deg   模型min°  模型max°")
        print(head)
        for sid, name in zip(IDS, NAMES):
            r1 = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
            r2 = packet.read2ByteTxRx(port, sid, REG_MIN_ANGLE)
            r3 = packet.read2ByteTxRx(port, sid, REG_MAX_ANGLE)
            if r1[1] or r2[1] or r3[1]:
                print(f"{name:13s} {sid:3d}  读取失败 (通信错误)")
                continue
            now, lo, hi = int(r1[0]), int(r2[0]), int(r3[0])
            mlo, mhi = MODEL_RANGE[name]
            import math
            print(f"{name:13s} {sid:3d} {now:5d} {lo:8d} {hi:8d} "
                  f"{deg(lo):8.1f} {deg(hi):8.1f} "
                  f"{math.degrees(mlo):9.1f} {math.degrees(mhi):9.1f}")
        port.closePort()


if __name__ == "__main__":
    main()
