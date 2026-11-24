"""Leader (COM4, hand) -> follower (COM3, real servo) teleop.

Leader is read-only (torque stays OFF). Follower torque is ON and tracks the
leader's *delta* from start: each arm keeps its own pose at t0 and moves by
whatever the leader moved, so a mismatched starting pose never snaps.

Safety: per-loop step cap (MAX_STEP), deadband against noise, clean torque
release on Ctrl+C / any error / MAX_RUNTIME_S timeout.

First-guess joint mapping (id -> sign). If a joint follows the wrong way, flip
that line; if it drifts from a wrong zero, add an offset tick.

Gripper (id 6) is range-mapped, not delta-copied: the leader's travel is
normalized over its own calibrated open/closed range and replayed over the
follower's, so a full squeeze reaches the follower's true end regardless of
the two arms' unequal spans (1265 vs 1448 ticks).
"""
import json
import time
import scservo_sdk as sms

LEADER, FOLLOWER, BAUD = "COM4", "COM3", 1_000_000
REG_TORQUE_EN = 40      # 1 byte, STS3215
REG_GOAL_POS = 42       # 2 bytes
REG_PRESENT_POS = 56    # 2 bytes
IDS = list(range(1, 7))

# servo id -> (sign, offset ticks). Identity first guess.
JOINTS = {
    1: (1, 0),   # shoulder_pan
    2: (1, 0),   # shoulder_lift
    3: (1, 0),   # elbow_flex
    4: (1, 0),   # wrist_flex
    5: (1, 0),   # wrist_roll
    6: (1, 0),   # gripper
}

DEADBAND = 3        # ticks, ignore leader jitter below this
MAX_STEP = 40       # ticks per loop, follower slew cap
LOOP_S = 0.02       # 50 Hz
MAX_RUNTIME_S = 600  # auto-release after 10 min
GRIP = 6            # gripper servo id: range-mapped, not delta
CALIB = "D:/sim2sim-soarm101/assets/gripper_calib.json"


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


def release(port, packet):
    for sid in IDS:
        packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 0)
    print("follower torque OFF")


lead_port, lead_pkt = open_chain(LEADER)
fol_port, fol_pkt = open_chain(FOLLOWER)
print(f"leader {LEADER} (read-only)  follower {FOLLOWER} (torque ON)")

with open(CALIB, encoding="utf-8") as f:
    _cal = json.load(f)
GL, GF = _cal[LEADER], _cal[FOLLOWER]   # closed_ticks / open_ticks per arm

l0 = read_all(lead_port, lead_pkt)
f0 = read_all(fol_port, fol_pkt)
target = dict(f0)
for sid in IDS:
    fol_pkt.write1ByteTxRx(fol_port, sid, REG_TORQUE_EN, 1)
for sid in IDS:
    fol_pkt.write2ByteTxRx(fol_port, sid, REG_GOAL_POS, f0[sid])
print(f"hold start pose; leader moved-delta mode; cap {MAX_STEP} ticks/loop")

start = time.time()
try:
    while time.time() - start < MAX_RUNTIME_S:
        t = time.time()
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
        time.sleep(max(0.0, LOOP_S - (time.time() - t)))
    print("10 min timeout, releasing")
except KeyboardInterrupt:
    print("stop")
except Exception as e:
    print(f"error: {e}")
finally:
    release(fol_port, fol_pkt)
    lead_port.closePort()
    fol_port.closePort()
