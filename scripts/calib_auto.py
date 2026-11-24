"""Full-auto two-arm calibration -- mechanical-stop presses, no human input.

For each arm (follower COM3, leader COM4) and each servo 1-6:
  - stationary noise sample (flaky-encoder detector)
  - gentle press to both mechanical stops (stall detect, torque escalation
    200 -> 520 if the joint cannot even travel 250 ticks, back-off after)
  - trajectories logged; a >90-tick jump between consecutive samples marks a
    linkage SNAP point (gripper over-center flip = the "乱转" suspect)

Follower id1-5 zero offsets are computed from the stop ticks using the already
verified signs (servo_calib.json): rad = sign*(t-offset)*RPT, so
offset = t_stop - sign*rad_end/RPT with rad_end = the sim range endpoint the
stop maps to. Gripper spans get rebuilt with an inset away from snap points.

Writes: assets/servo_calib.json (offsets), assets/gripper_calib.json (spans),
data/calib_auto/arm_spans.json (both arms, for future teleop normalization).

  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/calib_auto.py
"""
import json
import time
from pathlib import Path

import mujoco
import scservo_sdk as sms

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "assets" / "so101_mesh" / "so101_scene.xml"
CALIB_PATH = ROOT / "assets" / "servo_calib.json"
GRIP_PATH = ROOT / "assets" / "gripper_calib.json"
OUT_DIR = ROOT / "data" / "calib_auto"
BAUD = 1_000_000
REG_TORQUE_LIMIT = 38   # 2 bytes
REG_TORQUE_EN = 40      # 1 byte
REG_GOAL_POS = 42       # 2 bytes
REG_PRESENT_POS = 56    # 2 bytes
IDS = list(range(1, 7))
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"]
RAD_PER_TICK = 2 * 3.141592653589793 / 4096

PRESS_STEP, PRESS_SETTLE = 25, 0.04
STALL_TICKS, STALL_WINDOW = 10, 12
BACKOFF = 150
PRESS_LO, PRESS_HI = 150, 3945
MAX_TRAVEL = 2400
MIN_TRAVEL = 250          # below this a "stall" is not trusted
TORQUE_SOFT, TORQUE_HARD = 200, 520
SNAP_JUMP = 90            # ticks between consecutive samples = linkage snap
GRIP_INSET_FRAC = 0.04    # 4% inset each end of the gripper span
GRIP_INSET_MIN = 30


def open_chain(name):
    port = sms.PortHandler(name)
    if not (port.openPort() and port.setBaudRate(BAUD)):
        raise SystemExit(f"cannot open {name} @ {BAUD}")
    try:
        packet = sms.PacketHandler()
    except TypeError:
        packet = sms.PacketHandler(0)
    return port, packet


def read_one(port, packet, sid):
    r = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
    return (int(r[0]), r[1] == sms.COMM_SUCCESS)


def press(port, packet, sid, start, direction, torque):
    """Walk toward direction at low torque until stall. Returns
    (limit_tick, stalled, travel_ticks, snaps). Goal LEFT at the stop."""
    r = packet.write2ByteTxRx(port, sid, REG_TORQUE_LIMIT, torque)
    _ = r[0]
    goal, window, snaps, prev = start, [], [], None
    while True:
        nxt = goal + direction * PRESS_STEP
        if not (PRESS_LO <= nxt <= PRESS_HI) or abs(nxt - start) > MAX_TRAVEL:
            break
        goal = nxt
        r = packet.write2ByteTxRx(port, sid, REG_GOAL_POS, int(goal))
        _ = r[0]
        time.sleep(PRESS_SETTLE)
        pos, ok = read_one(port, packet, sid)
        if not ok:
            continue
        if prev is not None and abs(pos - prev) > SNAP_JUMP:
            snaps.append({"after_goal": int(goal), "jump": int(pos - prev)})
        prev = pos
        window.append(pos)
        window = window[-STALL_WINDOW:]
        if (len(window) == STALL_WINDOW
                and abs(window[-1] - window[0]) < STALL_TICKS):
            return int(window[-1]), True, abs(int(window[-1]) - start), snaps
    pos, _ = read_one(port, packet, sid)
    return int(pos), False, abs(int(pos) - start), snaps


def press_checked(port, packet, sid, start, direction):
    """Soft probe, then hard press. ONLY a hard-torque stall is the true
    mechanical stop: soft stalls are friction false stops (COM3 once stalled
    ~3000 ticks short of the real stop). Total travel from start must reach
    MIN_TRAVEL (gravity false-stall guard)."""
    tick, _, _, snaps = press(port, packet, sid, start, direction, TORQUE_SOFT)
    snaps = list(snaps)
    tick, stalled, _, snaps_h = press(port, packet, sid, tick, direction,
                                      TORQUE_HARD)
    snaps += snaps_h
    return tick, stalled and abs(tick - start) >= MIN_TRAVEL, snaps, TORQUE_HARD


def gripper_curve(port, packet, sid, t_lo, t_hi):
    """Fine sweep across the gripper span; returns per-step (goal, pos) log."""
    log = []
    for direction in (+1, -1):
        goal = t_lo if direction == +1 else t_hi
        while (direction == +1 and goal <= t_hi) or \
              (direction == -1 and goal >= t_lo):
            r = packet.write2ByteTxRx(port, sid, REG_GOAL_POS, int(goal))
            _ = r[0]
            time.sleep(0.05)
            pos, ok = read_one(port, packet, sid)
            if ok:
                log.append({"dir": direction, "goal": int(goal), "pos": int(pos)})
            goal += direction * 15
    return log


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    calib = json.loads(CALIB_PATH.read_text(encoding="utf-8"))
    gcal = json.loads(GRIP_PATH.read_text(encoding="utf-8"))

    m = mujoco.MjModel.from_xml_path(str(SCENE))
    ranges = {name: tuple(float(x) for x in m.joint(name).range)
              for name in JOINTS}

    result = {}
    for arm in ("COM3", "COM4"):
        port, packet = open_chain(arm)
        result[arm] = {}
        print(f"\n===== {arm} =====", flush=True)
        for sid in IDS:
            samples = []
            for _ in range(5):
                pos, ok = read_one(port, packet, sid)
                if ok:
                    samples.append(pos)
                time.sleep(0.03)
            spread = max(samples) - min(samples) if samples else -1
            noise_flag = "  <== 噪声/跳变!" if spread > 3 else ""
            print(f"id{sid} {JOINTS[sid-1]}: 静止采样 spread={spread} "
                  f"{samples}{noise_flag}", flush=True)

            start = samples[-1] if samples else 2048
            t_hi, ok_hi, snaps_hi, tq = press_checked(port, packet, sid,
                                                      start, +1)
            r = packet.write2ByteTxRx(port, sid, REG_GOAL_POS,
                                      int(max(PRESS_LO, t_hi - BACKOFF)))
            _ = r[0]
            time.sleep(0.4)
            mid, _ = read_one(port, packet, sid)
            t_lo, ok_lo, snaps_lo, _ = press_checked(port, packet, sid,
                                                     mid, -1)
            r = packet.write2ByteTxRx(port, sid, REG_GOAL_POS,
                                      int(min(PRESS_HI, t_lo + BACKOFF)))
            _ = r[0]
            time.sleep(0.4)
            r = packet.write2ByteTxRx(port, sid, REG_TORQUE_LIMIT, 1023)
            _ = r[0]
            r = packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 0)
            _ = r[0]

            snaps = snaps_hi + snaps_lo
            span = t_hi - t_lo
            print(f"  限位: low={t_lo} (可靠={ok_lo}) high={t_hi} "
                  f"(可靠={ok_hi}) span={span} 扭矩上限={tq}", flush=True)
            for s in snaps:
                print(f"  !! snap: goal={s['after_goal']} 跳 {s['jump']} tick",
                      flush=True)
            result[arm][sid] = dict(t_lo=t_lo, t_hi=t_hi, ok_lo=ok_lo,
                                    ok_hi=ok_hi, span=span, snaps=snaps,
                                    noise_spread=spread, start=start)

        if arm == "COM4":
            # gripper fine curve on the leader too (it is the hand trigger)
            g = result[arm][6]
            curve = gripper_curve(port, packet, 6, g["t_lo"], g["t_hi"])
            (OUT_DIR / "leader_gripper_curve.json").write_text(
                json.dumps(curve, indent=2), encoding="utf-8")
            jumps = [c for i, c in enumerate(curve)
                     if i and abs(c["pos"] - curve[i-1]["pos"]) > SNAP_JUMP]
            print(f"  id6 细扫 {len(curve)} 点, 跳变 {len(jumps)} 处", flush=True)
            result[arm][6]["curve_jumps"] = jumps
        port.closePort()

    # ---- follower offsets from verified signs ----
    print("\n===== 零位计算 (follower, 已验证符号) =====", flush=True)
    for sid in (1, 2, 3, 4, 5):
        c = calib[str(sid)]
        name = JOINTS[int(c["joint"])]
        lo, hi = ranges[name]
        s = int(c["sign"])
        r = result["COM3"][sid]
        offs = []
        rad_hi_end = hi if s == 1 else lo
        rad_lo_end = lo if s == 1 else hi
        if r["ok_hi"]:
            offs.append(r["t_hi"] - s * rad_hi_end / RAD_PER_TICK)
        if r["ok_lo"]:
            offs.append(r["t_lo"] - s * rad_lo_end / RAD_PER_TICK)
        if offs:
            c["offset"] = int(round(sum(offs) / len(offs)))
            span_rad = (r["t_hi"] - r["t_lo"]) * RAD_PER_TICK
            err = 100 * (span_rad - (hi - lo)) / (hi - lo)
            print(f"  {name}: offset={c['offset']} "
                  f"(行程 {span_rad:.2f} vs sim {hi-lo:.2f} rad, 偏差 {err:+.0f}%)",
                  flush=True)
        else:
            print(f"  {name}: 两端都不可靠, 保持 offset={c['offset']}", flush=True)
    CALIB_PATH.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    print(f"saved {CALIB_PATH}", flush=True)

    # ---- gripper spans with snap-aware inset ----
    print("\n===== 夹爪行程 (snap 内缩) =====", flush=True)
    for arm in ("COM3", "COM4"):
        r = result[arm][6]
        lo, hi = r["t_lo"], r["t_hi"]
        span = hi - lo
        inset = max(GRIP_INSET_MIN, int(span * GRIP_INSET_FRAC))
        snap_ticks = [s["after_goal"] for s in r["snaps"]] + \
                     [j["goal"] for j in r.get("curve_jumps", [])]
        for st in snap_ticks:
            if lo + inset < st < hi - inset:
                print(f"  {arm}: 行程中部 snap @ {st} -> 夹爪会翻, 需手查!",
                      flush=True)
        entry = gcal.setdefault(arm, {})
        entry["low"], entry["high"] = lo, hi
        entry["closed_ticks"] = lo + inset   # open = HIGH ticks (label kept)
        entry["open_ticks"] = hi - inset
        entry["start"] = entry.get("start", lo + inset)
        print(f"  {arm}: 安全区 [{entry['closed_ticks']}, "
              f"{entry['open_ticks']}] (原始 [{lo}, {hi}], 内缩 {inset})", flush=True)
    gcal["_labels"] = ("open = HIGH ticks, closed = LOW ticks "
                       "(visual confirm 2026-10-31)")
    GRIP_PATH.write_text(json.dumps(gcal, indent=2), encoding="utf-8")
    print(f"saved {GRIP_PATH}", flush=True)

    (OUT_DIR / "arm_spans.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(f"saved {OUT_DIR / 'arm_spans.json'}")
    print("\n完成。")


if __name__ == "__main__":
    main()
