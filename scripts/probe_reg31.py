"""Read-only probe: firmware Homing_Offset (reg 31) + Present_Position (reg 56)
+ Min/Max Position Limit (reg 9/11), compared against lerobot calib JSON.

Decides which tick frame our raw reads (reg 56 via scservo_sdk) live in:
  - firmware shift active?  reg31 == json homing_offset?
  - current reads shifted (mid ~2047) or raw?

Never writes any register.

  cd /d D:\sim2sim-soarm101 && set "PYTHONUTF8=1" && D:/Miniconda3/python.exe scripts/probe_reg31.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_angles import FOLLOWER, IDS, LEADER, NAMES, open_chain

REG_MIN, REG_MAX, REG_HOMING, REG_POS = 9, 11, 31, 56

CAL = {
    "follower": Path.home() / ".cache/huggingface/lerobot/calibration/robots"
                "/so_follower/zihao_follower_arm.json",
    "leader": Path.home() / ".cache/huggingface/lerobot/calibration/teleoperators"
              "/so_leader/zihao_leader_arm.json",
}
PORTS = {"leader": LEADER, "follower": FOLLOWER}


def i16(v):
    return v - 65536 if v >= 32768 else v


def main():
    for tag in ("follower", "leader"):
        cal = json.loads(CAL[tag].read_text(encoding="utf-8"))
        port, packet = open_chain(PORTS[tag])
        print(f"\n== {tag} ({PORTS[tag]}) ==")
        hdr = ("joint".ljust(13) + " pos  fw31  json_homing  min9  jmin  max11  jmax")
        print(hdr)
        for sid, name in zip(IDS, NAMES):
            r0 = packet.read2ByteTxRx(port, sid, REG_POS)
            r1 = packet.read2ByteTxRx(port, sid, REG_HOMING)
            r2 = packet.read2ByteTxRx(port, sid, REG_MIN)
            r3 = packet.read2ByteTxRx(port, sid, REG_MAX)
            if any(r[1] for r in (r0, r1, r2, r3)):
                print(f"{name:13s} read fail")
                continue
            c = cal[name]
            print(f"{name:13s} {int(r0[0]):4d} {i16(int(r1[0])):5d} "
                  f"{c['homing_offset']:11d}  {int(r2[0]):4d} {c['range_min']:5d} "
                  f"{int(r3[0]):5d} {c['range_max']:5d}")
        port.closePort()


if __name__ == "__main__":
    main()
