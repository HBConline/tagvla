"""Slow-ramp the follower arm to target ticks (6 joints, comma-separated).

  python scripts/move_ticks.py --ticks 2031,2068,2192,2102,2071,1838 [--port COM4]

Ramps each joint in small steps (~2 s total), then reads back and prints the
final REG_PRESENT_POS. Torque is enabled and LEFT ON (target reached).
"""
import argparse
import time

import scservo_sdk as sms

BAUD = 1_000_000
REG_PRESENT_POS = 56
REG_GOAL_POS = 42
REG_TORQUE_ENABLE = 40
IDS = [1, 2, 3, 4, 5, 6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", required=True)
    ap.add_argument("--port", default="COM4")
    args = ap.parse_args()
    target = [int(t) for t in args.ticks.split(",")]

    port = sms.PortHandler(args.port)
    try:
        packet = sms.PacketHandler()
    except TypeError:
        packet = sms.PacketHandler(0)
    if not port.openPort() or not port.setBaudRate(BAUD):
        raise SystemExit(f"cannot open {args.port} @ {BAUD}")

    # read current
    cur = []
    for sid in IDS:
        pos, res, _ = packet.write1ByteTxRx(port, sid, REG_TORQUE_ENABLE, 1)
        if res != sms.COMM_SUCCESS:
            raise SystemExit(f"torque id={sid} fail({res})")
        p, res, _ = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
        if res != sms.COMM_SUCCESS:
            raise SystemExit(f"read id={sid} fail({res})")
        cur.append(p)
    print("start:", cur)

    # ramp
    steps = 40
    for k in range(1, steps + 1):
        for sid, c, t in zip(IDS, cur, target):
            v = round(c + (t - c) * k / steps)
            packet.write2ByteTxRx(port, sid, REG_GOAL_POS, v)
        time.sleep(0.05)

    final = []
    for sid in IDS:
        p, res, _ = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
        final.append(p if res == sms.COMM_SUCCESS else -1)
    print("final:", final)
    port.closePort()


if __name__ == "__main__":
    main()
