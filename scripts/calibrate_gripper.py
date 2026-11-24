"""Gripper range calibration (id 6), both arms. Electric sweep, no hands.

Torque ON for id 6 only, torque limit low (GENTLE), goal swept in small steps
until the gripper stalls against its mechanical end. Both ends recorded to
assets/gripper_calib.json as raw ticks; which end is "open" is a label you
confirm after looking at the gripper.

Torque is released on exit. ~30 s per arm.
"""
import json
import time
import scservo_sdk as sms

PORTS = ["COM3", "COM4"]      # follower, leader
BAUD = 1_000_000
SID = 6
REG_TORQUE_LIMIT = 38   # 2 bytes, 0-1000
REG_TORQUE_EN = 40      # 1 byte
REG_GOAL_POS = 42       # 2 bytes
REG_PRESENT_POS = 56    # 2 bytes

TORQUE_LIMIT = 150      # 15% — presses gently into the stop
STEP = 25               # ticks per move
SETTLE = 0.03           # s between steps
STALL_TICKS = 10        # total advance over a window that counts as stuck
STALL_WINDOW = 12       # steps
BACKOFF = 120           # ticks to pull back before reversing
CALIB = "D:/sim2sim-soarm101/assets/gripper_calib.json"


def sweep(port, packet, start, direction):
    """Walk toward `direction` (-1 or +1) until the gripper stalls. Return limit tick."""
    goal = start
    window = []
    while 0 < goal < 4095:
        goal = max(0, min(4095, goal + direction * STEP))
        packet.write2ByteTxRx(port, SID, REG_GOAL_POS, goal)
        time.sleep(SETTLE)
        pos, r, _ = packet.read2ByteTxRx(port, SID, REG_PRESENT_POS)
        if r != sms.COMM_SUCCESS:
            continue
        window.append(pos)
        window = window[-STALL_WINDOW:]
        if len(window) == STALL_WINDOW and abs(window[-1] - window[0]) < STALL_TICKS:
            return window[-1]
    return goal


def calibrate(port_name):
    port = sms.PortHandler(port_name)
    assert port.openPort() and port.setBaudRate(BAUD), f"cannot open {port_name}"
    packet = sms.PacketHandler(0)
    pos, r, _ = packet.read2ByteTxRx(port, SID, REG_PRESENT_POS)
    assert r == sms.COMM_SUCCESS, f"{port_name} id{SID} not answering"
    start = pos
    packet.write2ByteTxRx(port, SID, REG_TORQUE_LIMIT, TORQUE_LIMIT)
    packet.write1ByteTxRx(port, SID, REG_TORQUE_EN, 1)
    print(f"{port_name}: start pos {start}, sweeping down (gentle)...")
    low = sweep(port, packet, start, -1)
    packet.write2ByteTxRx(port, SID, REG_GOAL_POS, max(0, low - BACKOFF))
    time.sleep(0.4)
    print(f"{port_name}: low end {low}, sweeping up...")
    high = sweep(port, packet, max(0, low - BACKOFF), +1)
    packet.write2ByteTxRx(port, SID, REG_GOAL_POS, start)
    time.sleep(0.3)
    packet.write1ByteTxRx(port, SID, REG_TORQUE_EN, 0)
    port.closePort()
    print(f"{port_name}: range [{low}, {high}] (span {high - low}), torque OFF")
    return {"low": low, "high": high, "start": start}


out = {}
for name in PORTS:
    out[name] = calibrate(name)

with open(CALIB, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"saved -> {CALIB}")
print("look at the grippers: tell me which end (low/high) is OPEN, I label it.")
