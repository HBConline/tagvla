"""One-pass interactive calibration: tick->sim SIGNS + ZERO OFFSETS.

leader->follower direction already verified (teleop_so101.py) -- untouched here.
Calibrates follower COM3 -> sim mapping in assets/servo_calib.json:

  Phase A  signs   -- per joint oscillate +150 ticks (roll 400), compare real
                      vs sim direction; --only 5 rechecks one joint
  Phase B  offsets -- pose real arm to match sim qpos=0 shown in the window,
                      measured ticks ARE the offsets (rad = sign*(t-offset)*RPT)
  Phase C  verify  -- free mirror: move arm by hand (torque OFF), sim must match

servo_calib.json is rewritten after Phase A and Phase B (incremental save).
Ends with os._exit(0): passive-viewer teardown segfaults on this machine.

  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/calibrate_all.py
  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/calibrate_all.py --limits 5
  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/calibrate_all.py --zero 1,2,3,4
  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/calibrate_all.py --selftest
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "assets" / "so101_mesh" / "so101_scene.xml"
CALIB_PATH = ROOT / "assets" / "servo_calib.json"
GRIP_PATH = ROOT / "assets" / "gripper_calib.json"
PORT, BAUD = "COM3", 1_000_000
REG_TORQUE_EN, REG_GOAL_POS, REG_PRESENT_POS = 40, 42, 56
IDS_ALL = list(range(1, 7))
IDS_CAL = [1, 2, 3, 4, 5]  # sid 6 (gripper) is range-mapped: no sign/offset
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper"]
RAD_PER_TICK = 2 * 3.141592653589793 / 4096
GRIPPER_RANGE = 1.74533  # sim joint range, 0 = closed
NUDGE = 150              # ticks ~= 13 deg, clearly visible
NUDGE_ROLL = 400         # wrist_roll: 13 deg too subtle, use ~35 deg
GOAL_LO, GOAL_HI = 512, 3584

# limit-cal (press to mechanical stop)
TORQUE_LIMIT_REG = 38    # 2 bytes, 0-1000
TORQUE_PRESS = 150       # 15% -- gentle press into the stop
TORQUE_RESTORE = 1023
PRESS_STEP, PRESS_SETTLE = 25, 0.04
STALL_TICKS, STALL_WINDOW = 10, 12
BACKOFF = 120
PRESS_LO, PRESS_HI = 250, 3845   # wrist stops land near 230/3870
MAX_TRAVEL = 2300                # hard cap from start (cable safety)


def load_calib():
    return json.loads(CALIB_PATH.read_text(encoding="utf-8"))


def parse_ids(s):
    return [int(x) for x in s.split(",") if x.strip()]


def save_calib(calib):
    CALIB_PATH.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    print(f"saved {CALIB_PATH}", flush=True)


def load_gripper():
    g = json.loads(GRIP_PATH.read_text(encoding="utf-8"))
    return g["COM3"]["closed_ticks"], g["COM3"]["open_ticks"]


# ---------- serial ----------

def open_chain(name):
    import scservo_sdk as sms
    port = sms.PortHandler(name)
    if not (port.openPort() and port.setBaudRate(BAUD)):
        raise SystemExit(f"cannot open {name} @ {BAUD}")
    try:
        packet = sms.PacketHandler()
    except TypeError:
        packet = sms.PacketHandler(0)  # SCS protocol end
    return port, packet


def read_present(port, packet):
    import scservo_sdk as sms
    out = {}
    for sid in IDS_ALL:
        r = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
        pos, result = r[0], r[1]
        if result != sms.COMM_SUCCESS:
            raise RuntimeError(f"read id={sid} failed ({result})")
        out[sid] = pos
    return out


def enable_torque(port, packet, hold):
    for sid in IDS_ALL:
        r = packet.write2ByteTxRx(port, sid, REG_GOAL_POS, hold[sid])
        _ = r[0]
        r = packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 1)
        _ = r[0]
    print("follower torque ON (hold present)", flush=True)


def release_torque(port, packet):
    for sid in IDS_ALL:
        r = packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 0)
        _ = r[0]
    print("follower torque OFF", flush=True)


def press_to_limit(port, packet, sid, start, direction, on_tick=None):
    """Walk toward direction (-1/+1 ticks) at low torque until the servo stalls
    against its mechanical stop. Returns (limit_tick, stalled?). Goal is LEFT at
    the stop (gentle pressure) so the pose can be compared -- caller backs off."""
    import scservo_sdk as sms
    r = packet.write2ByteTxRx(port, sid, TORQUE_LIMIT_REG, TORQUE_PRESS)
    _ = r[0]
    goal, window = start, []
    while True:
        nxt = goal + direction * PRESS_STEP
        if not (PRESS_LO <= nxt <= PRESS_HI):
            break
        if abs(nxt - start) > MAX_TRAVEL:
            break
        goal = nxt
        r = packet.write2ByteTxRx(port, sid, REG_GOAL_POS, int(goal))
        _ = r[0]
        time.sleep(PRESS_SETTLE)
        rr = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
        pos, res = rr[0], rr[1]
        if on_tick:
            on_tick()
        if res != sms.COMM_SUCCESS:
            continue
        window.append(pos)
        window = window[-STALL_WINDOW:]
        if (len(window) == STALL_WINDOW
                and abs(window[-1] - window[0]) < STALL_TICKS):
            return int(window[-1]), True
    rr = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
    return int(rr[0]), False


# ---------- sim ----------

def apply_ticks(m, d, ticks, calib, g_closed, g_open):
    """Follower ticks -> sim qpos via calib. Joints resolved BY NAME: the scene
    red_cube freejoint occupies MuJoCo joint id 0 (index lookup is off by one)."""
    for sid in IDS_ALL:
        c = calib[str(sid)]
        name = JOINTS[int(c["joint"])]
        adr = m.joint(name).qposadr[0]
        t = ticks[sid]
        if sid == 6:
            frac = (t - g_closed) / (g_open - g_closed)
            d.qpos[adr] = max(0.0, min(1.0, frac)) * GRIPPER_RANGE
        else:
            ang = c["sign"] * (t - c["offset"]) * RAD_PER_TICK
            lo, hi = m.joint(name).range
            d.qpos[adr] = min(max(ang, lo), hi)
    mujoco.mj_forward(m, d)


# ---------- interactive prompt (input() in thread, viewer keeps pumping) ----------

class Prompter:
    def __init__(self):
        self._ans = None

    def _read(self):
        try:
            self._ans = input().strip().lower()
        except EOFError:
            self._ans = "q"

    def ask(self, question, viewer=None, on_tick=None):
        self._ans = None
        print(question, flush=True)
        threading.Thread(target=self._read, daemon=True).start()
        while self._ans is None:
            if viewer is not None:
                if not viewer.is_running():
                    return "q"
                viewer.sync()
            if on_tick:
                on_tick()
            time.sleep(0.03)
        return self._ans


# ---------- phases ----------

class Oscillator:
    """Toggle goal between a and b so the motion direction is unmistakable."""
    def __init__(self, port, packet, sid, a, b, period=1.0):
        self.port, self.packet, self.sid = port, packet, sid
        self.a, self.b = int(a), int(b)
        self.period = period
        self.goal = self.a
        self.last = 0.0

    def tick(self):
        now = time.time()
        if now - self.last >= self.period:
            self.last = now
            self.goal = self.b if self.goal == self.a else self.a
            r = self.packet.write2ByteTxRx(self.port, self.sid,
                                           REG_GOAL_POS, self.goal)
            _ = r[0]

    def stop(self):
        r = self.packet.write2ByteTxRx(self.port, self.sid,
                                       REG_GOAL_POS, self.a)
        _ = r[0]


def phase_a(m, d, viewer, prompt, port, packet, calib, g_closed, g_open,
            ids=None):
    ids = IDS_CAL if ids is None else ids

    def tick():
        apply_ticks(m, d, read_present(port, packet), calib, g_closed, g_open)

    hold = read_present(port, packet)
    enable_torque(port, packet, hold)
    for sid in ids:
        c = calib[str(sid)]
        name = JOINTS[int(c["joint"])]
        p = hold[sid]
        nudge = NUDGE_ROLL if sid == 5 else NUDGE
        goal = p + nudge if p + nudge <= GOAL_HI else p - nudge
        if goal < GOAL_LO:
            goal = p + nudge
        osc = Oscillator(port, packet, sid, p, goal)

        def both():
            osc.tick()
            tick()

        while True:
            print(f"\n=== {name} (id{sid}) {p} <-> {int(goal)} 往复摆动中 ===",
                  flush=True)
            ans = prompt.ask(
                f"关节 {name}: 真机转向 vs MuJoCo 一致? [y/n/q退出] ",
                viewer, on_tick=both)
            if ans == "y":
                osc.stop()
                break
            if ans == "q":
                osc.stop()
                return False
            if ans == "n":
                c["sign"] *= -1
                print(f"  sign -> {c['sign']}，sim 已翻向，继续摆动再看",
                      flush=True)
                continue
            print("  输入 y/n/q", flush=True)
        t_end = time.time() + 0.7
        while time.time() < t_end:
            tick()
            time.sleep(0.03)
        hold[sid] = p
    save_calib(calib)
    return True


def phase_b(m, d, viewer, prompt, port, packet, calib, g_closed, g_open,
            ids=None):
    ids = IDS_CAL if ids is None else ids
    release_torque(port, packet)
    for sid in IDS_ALL:
        name = JOINTS[int(calib[str(sid)]["joint"])]
        d.qpos[m.joint(name).qposadr[0]] = 0.0
    mujoco.mj_forward(m, d)
    prompt.ask(
        "\n零位标定: 窗口里是 sim qpos=0 目标姿态。"
        "松手把真机掰成一模一样(可拖视角对比, 夹爪随意), 摆好回车: ",
        viewer)
    samples = [read_present(port, packet) for _ in range(3)]
    time.sleep(0.15)
    samples.append(read_present(port, packet))
    for sid in ids:
        t = round(sum(s[sid] for s in samples) / len(samples))
        c = calib[str(sid)]
        name = JOINTS[int(c["joint"])]
        c["offset"] = int(t)
        flag = "" if GOAL_LO <= t <= GOAL_HI else "  <-- 超出安全区, 检查姿态!"
        print(f"  {name} (id{sid}): offset = {t}{flag}", flush=True)
    save_calib(calib)


def phase_limit(m, d, viewer, prompt, port, packet, calib, g_closed, g_open,
                ids):
    """Sign + offset in one shot: press the servo into its mechanical stop
    (gentle torque, stall detect), then compare the STOP POSE against the two
    sim extreme poses. Static pose match -- no direction guessing. The chosen
    candidate sets the sign; the limit tick sets the offset."""
    def tick():
        apply_ticks(m, d, read_present(port, packet), calib, g_closed, g_open)

    def show_candidate(sid, ang):
        tick()
        name = JOINTS[int(calib[str(sid)]["joint"])]
        d.qpos[m.joint(name).qposadr[0]] = ang
        mujoco.mj_forward(m, d)

    hold = read_present(port, packet)
    enable_torque(port, packet, hold)
    for sid in ids:
        c = calib[str(sid)]
        name = JOINTS[int(c["joint"])]
        lo, hi = m.joint(name).range
        print(f"\n=== {name} (id{sid}) 限位标定: 慢推【高-tick】限位, 轻力矩 ===",
              flush=True)
        t_hi, hit_hi = press_to_limit(port, packet, sid, hold[sid], +1, tick)
        if not hit_hi:
            print("  警告: 安全区内没检测到机械堵转, 用端点值继续", flush=True)
        show_candidate(sid, hi)
        ans = prompt.ask(
            f"真机已顶到高-tick限位角 (tick={t_hi})。"
            f"sim 显示【正向最大角】, 两边姿态一致? [y/n/q] ", viewer)
        if ans == "q":
            return False
        if ans == "y":
            sign, rad_at_hi = 1, hi
        else:
            show_candidate(sid, lo)
            ans = prompt.ask("sim 换成【反向最大角】, 这次一致? [y/n/q] ", viewer)
            if ans == "q":
                return False
            if ans != "y":
                print("  两个候选都不像, 此轴跳过(原值不动), 换个视角重跑",
                      flush=True)
                r = packet.write2ByteTxRx(port, sid, REG_GOAL_POS,
                                          max(0, t_hi - BACKOFF))
                _ = r[0]
                time.sleep(0.4)
                continue
            sign, rad_at_hi = -1, lo
        off_hi = t_hi - sign * rad_at_hi / RAD_PER_TICK
        print(f"  候选定: sign={sign}, 限位 tick={t_hi} -> offset估计 {round(off_hi)}",
              flush=True)
        r = packet.write2ByteTxRx(port, sid, REG_GOAL_POS, max(0, t_hi - BACKOFF))
        _ = r[0]
        time.sleep(0.4)

        off = off_hi
        ans = prompt.ask("再顶【低-tick】限位取平均更稳? [y/n] ", viewer)
        if ans == "y":
            print("  慢推【低-tick】限位...", flush=True)
            t_lo, hit_lo = press_to_limit(port, packet, sid,
                                          max(0, t_hi - BACKOFF), -1, tick)
            if not hit_lo:
                print("  警告: 低端也没检测到堵转", flush=True)
            rad_at_lo = lo if sign == 1 else hi
            show_candidate(sid, rad_at_lo)
            ans = prompt.ask(
                f"真机顶到低-tick限位 (tick={t_lo})。sim 显示另一端极限, 一致? [y/n] ",
                viewer)
            if ans == "y":
                off_lo = t_lo - sign * rad_at_lo / RAD_PER_TICK
                off = (off_hi + off_lo) / 2
                span_real = (t_hi - t_lo) * RAD_PER_TICK
                span_sim = hi - lo
                if abs(span_real - span_sim) > 0.15 * span_sim:
                    print(f"  警告: 实测行程 {span_real:.2f} rad vs sim "
                          f"{span_sim:.2f} rad, 差 {100*(span_real-span_sim)/span_sim:.0f}%",
                          flush=True)
            r = packet.write2ByteTxRx(port, sid, REG_GOAL_POS,
                                      max(0, t_lo + BACKOFF))
            _ = r[0]
            time.sleep(0.4)

        c["sign"] = int(sign)
        c["offset"] = int(round(off))
        r = packet.write2ByteTxRx(port, sid, TORQUE_LIMIT_REG, TORQUE_RESTORE)
        _ = r[0]
        print(f"  => {name}: sign={sign}, offset={c['offset']}", flush=True)
        save_calib(calib)
        hold[sid] = read_present(port, packet)[sid]
    return True


def phase_c(m, d, viewer, prompt, port, packet, calib, g_closed, g_open):
    def tick():
        apply_ticks(m, d, read_present(port, packet), calib, g_closed, g_open)

    print("\n验证: 力矩 OFF, 手动掰真机, sim 应实时一致。", flush=True)
    while True:
        ans = prompt.ask(
            "多角度对比真机 vs sim。一致回车/y 结束; n=零位重标; s=符号重查: ",
            viewer, on_tick=tick)
        if ans in ("", "y"):
            return "done"
        if ans == "n":
            return "redo-zero"
        if ans == "s":
            return "redo-signs"
        print("  输入 y/n/s", flush=True)


# ---------- selftest (no serial) ----------

def selftest():
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    calib = load_calib()
    g_closed, g_open = load_gripper()
    ticks = {1: 2200, 2: 1900, 3: 2300, 4: 2048, 5: 2048, 6: 2500}
    apply_ticks(m, d, ticks, calib, g_closed, g_open)
    print("selftest qpos:", [round(float(q), 4) for q in d.qpos])
    for sid in IDS_ALL:
        name = JOINTS[int(calib[str(sid)]["joint"])]
        adr = m.joint(name).qposadr[0]
        print(f"  id{sid} {name}: qposadr={adr} q={d.qpos[adr]:.4f}")
    # qpos=0 reachable: all joints mid-range
    for name in JOINTS:
        lo, hi = m.joint(name).range
        assert lo <= 0.0 <= hi, name
    print("selftest OK: name-based mapping sane, qpos=0 in range")


# ---------- main ----------

def main():
    if os.environ.get("PYTHONUTF8") != "1":
        env = dict(os.environ, PYTHONUTF8="1")
        os.execve(sys.executable, [sys.executable] + sys.argv, env)

    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", default="",
                    help="comma-separated servo ids for Phase A wiggle, e.g. 5")
    ap.add_argument("--limits", default="",
                    help="limit-cal (sign+offset at mechanical stop) for ids")
    ap.add_argument("--zero", default="",
                    help="zero-offset pose match for ids, e.g. 1,2,3,4")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    only = parse_ids(args.only) or IDS_CAL
    limit_ids = parse_ids(args.limits)
    zero_ids = parse_ids(args.zero)

    import mujoco
    import mujoco.viewer

    calib = load_calib()
    g_closed, g_open = load_gripper()
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    port, packet = open_chain(PORT)
    prompt = Prompter()
    code = 0
    try:
        with mujoco.viewer.launch_passive(m, d) as viewer:
            viewer.cam.lookat[:] = [0, 0, 0.15]
            viewer.cam.distance = 0.85
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -22
            if limit_ids or zero_ids:
                ok = True
                if limit_ids:
                    ok = phase_limit(m, d, viewer, prompt, port, packet,
                                     calib, g_closed, g_open, limit_ids)
                if ok and zero_ids:
                    phase_b(m, d, viewer, prompt, port, packet,
                            calib, g_closed, g_open, ids=zero_ids)
                while ok:
                    verdict = phase_c(m, d, viewer, prompt, port, packet,
                                      calib, g_closed, g_open)
                    if verdict == "done":
                        break
                    if verdict == "redo-zero":
                        phase_b(m, d, viewer, prompt, port, packet,
                                calib, g_closed, g_open,
                                ids=(zero_ids or IDS_CAL))
                    elif verdict == "redo-signs":
                        ok = phase_a(m, d, viewer, prompt, port, packet,
                                     calib, g_closed, g_open, ids=IDS_CAL)
                code = 0 if ok else 1
            elif not phase_a(m, d, viewer, prompt, port, packet,
                             calib, g_closed, g_open, ids=only):
                code = 1
            else:
                while True:
                    phase_b(m, d, viewer, prompt, port, packet,
                            calib, g_closed, g_open, ids=IDS_CAL)
                    verdict = phase_c(m, d, viewer, prompt, port, packet,
                                      calib, g_closed, g_open)
                    if verdict == "done":
                        break
                    if verdict == "redo-signs":
                        if not phase_a(m, d, viewer, prompt, port, packet,
                                       calib, g_closed, g_open):
                            code = 1
                            break
    except KeyboardInterrupt:
        print("\n中断")
        code = 1
    finally:
        try:
            release_torque(port, packet)
            port.closePort()
        except Exception:
            pass
        save_calib(calib)

    print("\n最终 servo_calib.json:", flush=True)
    print(json.dumps(calib, indent=2), flush=True)
    os._exit(code)  # viewer teardown segfaults here -- skip it


if __name__ == "__main__":
    main()
