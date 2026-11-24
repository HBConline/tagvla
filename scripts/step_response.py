"""Servo step-response identification: real SO-101 vs MuJoCo.

Purpose (plan stage 0): fit MuJoCo position-actuator kp/kv + joint damping to the
real STS3215 closed-loop step response. One joint steps at a time.

Usage:
  # real arm, all arm joints (IDs 1-5), CSV per joint -> data/step_real/
  python scripts/step_response.py real --port COM3 --delta 200

  # MuJoCo scene, same step, CSV per joint -> data/step_sim/
  python scripts/step_response.py sim --delta 200

  # metrics side by side
  python scripts/step_response.py compare data/step_real data/step_sim

Units: ticks (4096/rev) on both sides -- sim converts via ticks_to_rad.
Gripper (ID 6) is excluded: different mechanism + parameterization (see plan).
"""
import argparse
import csv
import math
import time
from pathlib import Path

RAD_PER_TICK = 2 * math.pi / 4096
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
IDS = [1, 2, 3, 4, 5]
HOME_TICKS = 2048
REG_TORQUE_EN, REG_GOAL_POS, REG_PRESENT_POS = 40, 42, 56
SCENE_XML = "assets/so101_mesh/so101_scene.xml"


def ticks_to_rad(t):
    return (t - 2048) * RAD_PER_TICK


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ms", "goal_ticks", "present_ticks"])
        w.writerows(rows)
    print(f"  saved {path} ({len(rows)} samples)")


# ── real arm ──────────────────────────────────────────────────────────────
def run_real(port_name, delta, hz, dur, outdir, settle):
    import scservo_sdk as sms

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    port = sms.PortHandler(port_name)
    if not (port.openPort() and port.setBaudRate(1_000_000)):
        raise SystemExit(f"cannot open {port_name}")
    try:
        packet = sms.PacketHandler()
    except TypeError:
        packet = sms.PacketHandler(0)

    def read_one(sid):
        for _ in range(3):
            pos, result, _ = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
            if result == sms.COMM_SUCCESS:
                return pos
            time.sleep(0.002)
        raise RuntimeError(f"read id={sid} failed")

    try:
        for sid in IDS:
            packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 1)
            packet.write2ByteTxRx(port, sid, REG_GOAL_POS, HOME_TICKS)
        time.sleep(1.0)  # settle at home

        for sid in IDS:
            home = read_one(sid)
            goal = home + delta
            rows = []
            dt = 1.0 / hz
            t0 = time.perf_counter()
            packet.write2ByteTxRx(port, sid, REG_GOAL_POS, int(goal))
            n = int(dur * hz)
            for i in range(n):
                now = (time.perf_counter() - t0) * 1000
                rows.append((round(now, 2), goal, read_one(sid)))
                nxt = t0 + (i + 1) * dt
                while time.perf_counter() < nxt:
                    pass
            write_csv(out / f"id{sid}_{JOINTS[sid - 1]}.csv", rows)
            packet.write2ByteTxRx(port, sid, REG_GOAL_POS, int(home))
            time.sleep(settle)
    finally:
        for sid in IDS:
            try:
                packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 0)
            except Exception:
                pass
        port.closePort()
        print("torque OFF")


# ── MuJoCo ────────────────────────────────────────────────────────────────
def run_sim(delta, hz, dur, outdir, settle, scene, kp, damp_scale, vmax, tmax):
    import mujoco

    import servo_model

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    mujoco.set_mjcb_control(None)  # drop any stale callback before reload
    m = mujoco.MjModel.from_xml_path(scene)
    d = mujoco.MjData(m)
    arm = {k: v for k, v in dict(kp=kp, damp_scale=damp_scale, vmax=vmax, tmax=tmax).items()
           if v is not None}
    servo_model.attach(m, d, arm=arm)
    # identification runs on a FREE arm (matches the real test): park the cube
    # and switch off every collision except the moving robot chain
    root_bid = m.body("shoulder_link").id
    moving_bodies = set()
    for b in range(1, m.nbody):
        anc = b
        while anc > 0:
            if anc == root_bid:
                moving_bodies.add(b)
                break
            anc = m.body_parentid[anc]
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in moving_bodies:
            m.geom_contype[g] = 0
            m.geom_conaffinity[g] = 0
    for j in range(m.njnt):
        if m.jnt_type[j] == 0:  # free joint = cube
            adr = m.jnt_qposadr[j]
            d.qpos[adr:adr + 3] = [2.0, 0.0, 1.0]
    mujoco.mj_forward(m, d)

    def jid(name):
        return m.joint(name).qposadr[0]

    def aid(name):
        return m.actuator(name + "_act").id

    # home: gravity-compensated hold at tick home
    home_rad = ticks_to_rad(HOME_TICKS)
    for name in JOINTS:
        d.qpos[jid(name)] = home_rad
        d.ctrl[aid(name)] = home_rad
    for _ in range(500):
        mujoco.mj_step(m, d)

    for name in JOINTS:
        q0 = float(d.qpos[jid(name)])
        goal_rad = q0 + delta * RAD_PER_TICK
        rows = []
        # record at hz while stepping at model dt
        sample_every = max(1, round(1.0 / hz / m.opt.timestep))
        n = int(dur / m.opt.timestep)
        d.ctrl[aid(name)] = goal_rad
        t0 = d.time
        for i in range(n):
            mujoco.mj_step(m, d)
            if i % sample_every == 0:
                rows.append((round((d.time - t0) * 1000, 2),
                             round(goal_rad / RAD_PER_TICK + 2048, 1),
                             round(float(d.qpos[jid(name)]) / RAD_PER_TICK + 2048, 2)))
        write_csv(out / f"id{IDS[JOINTS.index(name)]}_{name}.csv", rows)
        d.ctrl[aid(name)] = q0
        for _ in range(int(settle / m.opt.timestep)):
            mujoco.mj_step(m, d)
    print("sim done")


# ── metrics ───────────────────────────────────────────────────────────────
def metrics(rows):
    goal = rows[0][1]
    p0 = rows[0][2]
    span = goal - p0
    if abs(span) < 1:
        return None
    def rel(p):
        return (p - p0) / span
    t_rise = None
    peak = max((r[2] for r in rows), key=lambda p: (p - p0) * (1 if span > 0 else -1)) if span > 0 \
        else min((r[2] for r in rows), key=lambda p: p)
    overshoot = (rel(peak) - 1.0) * 100
    t_settle = None
    for t, g, p in rows:
        if t_rise is None and rel(p) >= 0.9:
            t_rise = t
        if abs(rel(p) - 1.0) > 0.02:
            t_settle = None
        elif t_settle is None:
            t_settle = t
    steady = rows[-1][2]
    return dict(t_rise=t_rise, overshoot=round(overshoot, 1),
                t_settle=t_settle, sse_ticks=round(steady - goal, 1))


def load_dir(d):
    out = {}
    for f in sorted(Path(d).glob("*.csv")):
        with open(f) as fh:
            rows = [(float(r[0]), float(r[1]), float(r[2]))
                    for r in list(csv.reader(fh))[1:]]
        out[f.stem] = rows
    return out


def run_compare(dir_real, dir_sim):
    reals, sims = load_dir(dir_real), load_dir(dir_sim)
    names = [n for n in reals if n in sims]
    print(f"{'joint':<22} {'src':<5} {'rise_ms':>8} {'overshoot%':>11} {'settle_ms':>10} {'sse_ticks':>10}")
    for n in names:
        for tag, rows in (("real", reals[n]), ("sim", sims[n])):
            met = metrics(rows)
            if met is None:
                continue
            print(f"{n:<22} {tag:<5} {str(met['t_rise']):>8} {met['overshoot']:>11} "
                  f"{str(met['t_settle']):>10} {met['sse_ticks']:>10}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_real = sub.add_parser("real", help="step the real arm over serial")
    p_real.add_argument("--port", default="COM3")
    p_real.add_argument("--delta", type=int, default=200, help="step size in ticks")
    p_real.add_argument("--hz", type=float, default=100.0)
    p_real.add_argument("--dur", type=float, default=1.5, help="record seconds per joint")
    p_real.add_argument("--settle", type=float, default=1.0)
    p_real.add_argument("--outdir", default="data/step_real")

    p_sim = sub.add_parser("sim", help="step the MuJoCo scene")
    p_sim.add_argument("--delta", type=int, default=200)
    p_sim.add_argument("--hz", type=float, default=100.0)
    p_sim.add_argument("--dur", type=float, default=1.5)
    p_sim.add_argument("--settle", type=float, default=1.0)
    p_sim.add_argument("--outdir", default="data/step_sim")
    p_sim.add_argument("--scene", default=SCENE_XML)
    p_sim.add_argument("--kp", type=float, default=None, help="servo position gain")
    p_sim.add_argument("--damp-scale", type=float, default=None,
                       help="dof damping = scale*2*sqrt(kp*J)")
    p_sim.add_argument("--vmax", type=float, default=None, help="target slew limit rad/s")
    p_sim.add_argument("--tmax", type=float, default=None, help="torque limit N*m")

    p_cmp = sub.add_parser("compare", help="metrics table real vs sim")
    p_cmp.add_argument("dir_real")
    p_cmp.add_argument("dir_sim")

    args = ap.parse_args()
    if args.cmd == "real":
        run_real(args.port, args.delta, args.hz, args.dur, args.outdir, args.settle)
    elif args.cmd == "sim":
        run_sim(args.delta, args.hz, args.dur, args.outdir, args.settle,
                args.scene, args.kp, args.damp_scale, args.vmax, args.tmax)
    else:
        run_compare(args.dir_real, args.dir_sim)


if __name__ == "__main__":
    main()
