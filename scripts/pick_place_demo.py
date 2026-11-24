"""Pick-and-place demo in MuJoCo -- pure simulation, no hardware.

Plan first, move after: every waypoint is solved with IK BEFORE any motion;
planning failure aborts with the arm still at home (a failed IK used to flail
the arm and fling the cube across the floor).

Kinematic notes (probed, see scripts/_diag_pick.py):
  - SO-101 wrist_flex is only +-95 deg, so a fingers-down tip cannot go above
    z=0.08 at x~0.2. Work at z<=0.06: same IK branch as the grasp height, and
    0.08 sits right on the reachability edge (solver stalls below it).
  - Home pose has fingers horizontal; the home->pre-grasp travel is therefore
    a JOINT move (Cartesian fingers-down lines near home are unreachable).
  - Orientation error must be (z_axis - [0,0,1]), not a cross product: cross
    is zero at the antipodal point and the solver locks onto fingers-up.
  - IK step is min-norm least squares, NOT damped normal equations: the
    wrist_roll column of J is ~0 (roll does not move the tip), so JJ' is
    rank-deficient and (JJ'+1e-6 I)^-1 amplifies the null direction into a
    clipped random walk that stalls 2 cm short of the target.

Carry is a KINEMATIC attach (datawhalechina/every-embodied scripted-demo
convention): after 闭爪 the cube locks to the TCP frame and is teleported
along; at 开爪 it is pinned on the table and settled with damped velocities
before the jaw opens. Fingers stay PD-driven, but no contact solver touches
the cube mid-air -- mesh-hull squeeze physics flung it every which way.
Physics grasp stays a stage-2 roadmap item.

  set "PYTHONUTF8=1" && D:/Miniconda3/python.exe scripts/pick_place_demo.py --check  # plan only
  set "PYTHONUTF8=1" && D:/Miniconda3/python.exe scripts/pick_place_demo.py          # headless
  set "PYTHONUTF8=1" && D:/Miniconda3/python.exe scripts/pick_place_demo.py --gui    # watch
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "assets" / "so101_mesh" / "so101_scene.xml"

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL = ARM + ["gripper"]
# gripper MOUTH center in gripper_link frame (measured, _diag8/_diag10: the
# frame probe point sits inside the fixed finger's solid -- the cube must be
# gripped 1cm/3cm off it or the fingers clip through the cube)
TCP_LOCAL = np.array([0.003546, -0.029696, -0.098315])
Z_UP = np.array([0.0, 0.0, 1.0])     # gripper z-axis target = fingers down
KP = np.array([30.0, 30.0, 30.0, 25.0, 15.0, 5.0])
KD = np.array([3.0, 3.0, 3.0, 2.5, 1.5, 0.0])
TQ_ARM, TQ_GRIP = 10.0, 2.0          # clip torque (scene actuatorfrcrange)
SUBSTEPS = 20                        # physics steps per control tick
GRIP_OPEN, GRIP_CLOSE = 1.5, 0.11    # width-matched close (every-embodied trick:
                                     # fingers stop AT the cube faces, so no
                                     # clipping even with floor-only collision;
                                     # q=0.15 jaw hull touches cube, 0.11 bites 1mm)
MOVE_STEP = 0.004                    # rad per sim step along a move
DT = 0.002
CUBE0 = (0.20, 0.0, 0.022)           # demo resets the cube here at boot
CUBE_HALF = 0.022                    # cube half-size; pin z at detach
PLACE_CANDIDATES = [(0.14, -0.14), (0.12, -0.12), (0.10, -0.10)]
PRE_H, LIFT_H = 0.07, 0.06            # grasp z comes from settled cube center
SEG_LEN = 0.02                       # Cartesian subdivision [m]
IK_POS_OK, IK_ROT_OK = 0.005, 0.10   # convergence thresholds (checked apart)


def load_scene():
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    # Substep physics: the explicit -KD*qvel term in servo() is applied via
    # qfrc_applied, which MuJoCo treats as a constant per step. At dt=0.002
    # the damping number KD*dt/M is ~25 at the wrist (M~2e-4 kg m^2) --
    # velocity flips sign every step and the torque clip bounds it into a
    # limit cycle: the arm never sits on its command (qerr up to 1.7 rad).
    # dt = DT/SUBSTEPS = 1e-4 brings KD*dt/M under 2 everywhere.
    m.opt.timestep = DT / SUBSTEPS      # this build keeps timestep in mjOption
    return m


def make_ids(m):
    ids = SimpleNamespace()
    ids.qadr = [m.joint(n).qposadr[0] for n in ALL]
    ids.dadr = [m.joint(n).dofadr[0] for n in ALL]
    ids.lo = np.array([m.joint(n).range[0] for n in ARM])
    ids.hi = np.array([m.joint(n).range[1] for n in ARM])
    ids.tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper_link")
    ids.cube = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    jnt = int(m.body("red_cube").jntadr[0])
    ids.cube_qadr = int(m.jnt_qposadr[jnt])
    ids.cube_dadr = int(m.jnt_dofadr[jnt])
    return ids


def tip_pose(m, d, ids, q):
    """Forward kinematics of the finger-tip frame at joint target q."""
    d.qpos[ids.qadr] = q
    mujoco.mj_forward(m, d)
    r = d.xmat[ids.tip].reshape(3, 3)
    return d.xpos[ids.tip] + r @ TCP_LOCAL, r[:, 2]


def axis_align_err(zc, zt):
    """Rotation vector taking zc onto zt (2 effective DOF). Unlike (zc - zt)
    its Jacobian IS the angular Jacobian jacr, so no limit cycle. Unlike
    cross(zc, zt) it is zero at the antipodal point only when truly aligned."""
    c = np.cross(zc, zt)
    s = float(np.linalg.norm(c))
    d = float(np.dot(zc, zt))
    if s < 1e-9:
        if d > 0:
            return np.zeros(3)
        perp = np.cross(zc, (1.0, 0.0, 0.0))
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(zc, (0.0, 1.0, 0.0))
        return np.pi * perp / np.linalg.norm(perp)
    return np.arctan2(s, d) * (c / s)


def solve_ik(m, d, ids, pos, q_init, z_target=None, rot_w=1.0, iters=500):
    """Min-norm least-squares IK. Error = position + rot_w * rotation-vector
    alignment of the gripper z-axis. Returns (q, pos_e, rot_e) of the best
    iterate. z_target lets transit waypoints hold a tilted gripper
    (fingers-down is unreachable up high); rot_w<1 lets position win when the
    5-DOF arm cannot do both at a transit point."""
    zt = Z_UP if z_target is None else np.asarray(z_target, dtype=float)
    q = np.array(q_init, dtype=float)
    best = (q.copy(), 1e9, 1e9)
    for _ in range(iters):
        tcp, zc = tip_pose(m, d, ids, q)
        e = np.concatenate([np.asarray(pos) - tcp,
                            rot_w * axis_align_err(zc, zt)])
        pos_e = float(np.linalg.norm(e[:3]))
        rot_e = float(np.linalg.norm(axis_align_err(zc, zt)))
        if pos_e + rot_e < best[1] + best[2]:
            best = (q.copy(), pos_e, rot_e)
        if pos_e < 0.002 and rot_e < 0.05:
            break
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jacp, jacr, tcp, ids.tip)
        j = np.vstack([jacp, jacr])[:, ids.dadr[:5]]
        # min-norm lstsq: J is rank-deficient (wrist_roll moves neither the
        # tip nor the z-axis), normal-equation DLS would amplify the null
        # direction and stall. rcond truncates the singular directions.
        dq = np.linalg.lstsq(j, e, rcond=1e-2)[0]
        # scale, never clip: per-component clipping distorts the step
        # direction and the solver walks away from the target.
        scale = float(np.max(np.abs(dq)))
        if scale > 0.05:
            dq = dq * (0.05 / scale)
        q[:5] = np.clip(q[:5] + dq, ids.lo, ids.hi)
    d.qpos[ids.qadr] = best[0]
    mujoco.mj_forward(m, d)
    return best


def multi_seed_ik(m, d, ids, pos, q_warm, z_target=None, rot_w=1.0):
    """Several seeds, then keep the branch closest to q_warm among converged
    solutions (branch continuity keeps the joint-walk short)."""
    rng = np.random.default_rng(0)
    seeds = [
        np.array(q_warm, dtype=float),
        np.array([0.0, -0.2, 0.35, 1.4, 0.0, GRIP_OPEN]),
        np.array([0.0, 0.9, -1.2, -0.6, 0.0, GRIP_OPEN]),
        np.array([0.0, -1.2, 1.5, 1.0, 0.0, GRIP_OPEN]),
    ]
    for _ in range(6):
        seeds.append(np.append(rng.uniform(ids.lo, ids.hi), GRIP_OPEN))
    results = [solve_ik(m, d, ids, pos, s, z_target, rot_w) for s in seeds]
    good = [r for r in results if r[1] < IK_POS_OK and r[2] < IK_ROT_OK]
    if good:
        return min(good, key=lambda r: float(np.linalg.norm(r[0][:5] - q_warm[:5])))
    return min(results, key=lambda r: r[1] + r[2])


def solve_point(m, d, ids, pos, q_warm, multi, z_target=None, rot_w=1.0):
    if multi:
        return multi_seed_ik(m, d, ids, pos, q_warm, z_target, rot_w)
    q, pos_e, rot_e = solve_ik(m, d, ids, pos, q_warm, z_target, rot_w)
    if pos_e < IK_POS_OK and rot_e < IK_ROT_OK:
        return q, pos_e, rot_e
    return multi_seed_ik(m, d, ids, pos, q_warm, z_target, rot_w)  # warm miss


def plan(m, d, ids, goals, q_home):
    """Solve every waypoint before any motion. Returns samples or None."""
    samples = []
    q_prev = np.array(q_home, dtype=float)
    p_prev, _ = tip_pose(m, d, ids, q_prev)        # true home tip
    zt_prev = None
    for label, pos, grip, hold_steps, mode, zt, rw in goals:
        pos = np.asarray(pos, dtype=float)
        if mode == "joint":
            subs = [pos]
        else:
            dist = float(np.linalg.norm(pos - p_prev))
            n = 1 if dist < SEG_LEN else int(dist / SEG_LEN) + 1
            subs = [p_prev + (pos - p_prev) * si / n for si in range(1, n + 1)]
        for i, p in enumerate(subs):
            # blend gripper orientation across subs: a single-segment 34 deg
            # rotation sweeps the finger geoms through the cube (bat 1.4 m).
            # Last sub lands exactly on the goal zt.
            a = (i + 1) / len(subs)
            zt_i = zt if zt_prev is None else (1 - a) * zt_prev + a * zt
            zt_i = np.asarray(zt_i, dtype=float)
            nrm = float(np.linalg.norm(zt_i))
            if nrm > 1e-9:
                zt_i = zt_i / nrm
            q, pos_e, rot_e = solve_point(m, d, ids, p, q_prev,
                                          mode == "joint", zt_i, rw)
            if pos_e >= IK_POS_OK or rot_e >= IK_ROT_OK:
                print(f"PLAN FAIL: [{label}] pos={pos_e:.3f} rot={rot_e:.3f} "
                      f"p={np.round(p, 3)}", flush=True)
                return None
            q_prev = q
            samples.append({"label": label, "q": q, "grip": grip, "hold": 0})
        tcp, zc = tip_pose(m, d, ids, q_prev)
        samples[-1]["hold"] = hold_steps
        p_prev = tcp
        zt_prev = np.asarray(zt, dtype=float)
        print(f"plan ok: [{label}] {len(subs)} 点 pos={pos_e:.4f} rot={rot_e:.4f} "
              f"tip={np.round(tcp, 3)} zaxis={np.round(zc, 2)}", flush=True)
    return samples


def servo(m, d, q_cmd, ids):
    """One control tick = SUBSTEPS physics steps; PD recomputed each substep
    so the damping term tracks qvel (explicit damping needs dt < 2M/KD)."""
    for _ in range(SUBSTEPS):
        tau = np.zeros(m.nv)
        for k in range(len(ALL)):
            da = ids.dadr[k]
            tau[da] = (d.qfrc_bias[da]
                       + KP[k] * (q_cmd[k] - d.qpos[ids.qadr[k]])
                       - KD[k] * d.qvel[da])
        tau[ids.dadr[:5]] = np.clip(tau[ids.dadr[:5]], -TQ_ARM, TQ_ARM)
        tau[ids.dadr[5]] = np.clip(tau[ids.dadr[5]], -TQ_GRIP, TQ_GRIP)
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[ids.dadr] = tau[ids.dadr]
        mujoco.mj_step(m, d)


def sync(viewer, t_step):
    if viewer is not None:
        viewer.sync()
        time.sleep(max(0.0, DT - (time.time() - t_step)))


def live_tcp(d, ids):
    """Current finger-tip frame pose from the live (stepped) state."""
    r = d.xmat[ids.tip].reshape(3, 3)
    return d.xpos[ids.tip] + r @ TCP_LOCAL, r


def attach_cube(m, d, ids):
    """Kinematic attach (every-embodied convention): lock the cube to the TCP
    frame. Only attaches if the cube actually sits in the gripper -- honest
    gate, a knocked-away cube means this pick is skipped, not faked."""
    ee_pos, ee_rot = live_tcp(d, ids)
    qadr, dadr = ids.cube_qadr, ids.cube_dadr
    obj_rot = np.zeros(9)
    mujoco.mju_quat2Mat(obj_rot, d.qpos[qadr + 3:qadr + 7])
    rel = ee_rot.T @ (d.qpos[qadr:qadr + 3] - ee_pos)
    ok = bool(np.linalg.norm(rel[:2]) < 0.025 and abs(rel[2]) < 0.045)
    d.qvel[dadr:dadr + 6] = 0.0
    m.body_gravcomp[ids.cube] = 1.0 if ok else 0.0   # float only when attached
    return ok, rel, ee_rot.T @ obj_rot.reshape(3, 3)


def carry_update(d, ids, offset, rotmat):
    """Teleport the attached cube to follow the TCP frame."""
    ee_pos, ee_rot = live_tcp(d, ids)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (ee_rot @ rotmat).reshape(-1))
    qadr, dadr = ids.cube_qadr, ids.cube_dadr
    d.qpos[qadr:qadr + 3] = ee_pos + ee_rot @ offset
    d.qpos[qadr + 3:qadr + 7] = quat
    d.qvel[dadr:dadr + 6] = 0.0


def detach_cube(m, d, ids, place):
    """Pin the cube on the table before the jaw opens -- a free cube would be
    batted by the opening mesh hull (every-embodied: pin, settle, then open)."""
    qadr, dadr = ids.cube_qadr, ids.cube_dadr
    d.qpos[qadr:qadr + 3] = (place[0], place[1], CUBE_HALF)
    d.qpos[qadr + 3:qadr + 7] = (1.0, 0.0, 0.0, 0.0)
    d.qvel[dadr:dadr + 6] = 0.0
    m.body_gravcomp[ids.cube] = 0.0
    mujoco.mj_forward(m, d)


def execute(m, d, ids, samples, viewer, place):
    """Joint-walk through planned samples; returns max cube z while carried."""
    q_from = d.qpos[ids.qadr].copy()
    max_z = 0.0
    carry = None                      # (offset, rotmat) once attached
    for s in samples:
        if s["label"] == "开爪" and carry is not None:
            detach_cube(m, d, ids, place)
            carry = None
        n = max(2, int(np.max(np.abs(s["q"] - q_from)) / MOVE_STEP))
        for q in np.linspace(q_from, s["q"], n):
            t0 = time.time()
            qc = q.copy()
            qc[5] = s["grip"]
            servo(m, d, qc, ids)
            if carry is not None:
                carry_update(d, ids, *carry)
                max_z = max(max_z, float(d.xpos[ids.cube][2]))
            sync(viewer, t0)
        for _ in range(s["hold"]):
            t0 = time.time()
            qc = s["q"].copy()
            qc[5] = s["grip"]
            servo(m, d, qc, ids)
            if carry is not None:
                carry_update(d, ids, *carry)
                max_z = max(max_z, float(d.xpos[ids.cube][2]))
            elif s["label"] == "开爪":
                # settle: damp residual velocity, never let it sink the floor
                d.qvel[ids.cube_dadr:ids.cube_dadr + 6] *= 0.2
                if d.qpos[ids.cube_qadr + 2] < CUBE_HALF:
                    d.qpos[ids.cube_qadr + 2] = CUBE_HALF
                    d.qvel[ids.cube_dadr + 2] = 0.0
            sync(viewer, t0)
        q_from = s["q"]
        if s["label"] == "闭爪":
            ok, offset, rotmat = attach_cube(m, d, ids)
            carry = (offset, rotmat) if ok else None
            print(f"attach: {'OK' if ok else 'FAIL 方块没进夹爪, 跳过搬运'}",
                  flush=True)
        print(f"{s['label']}: cube={np.round(d.xpos[ids.cube], 3)}", flush=True)
    return max_z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    m = load_scene()
    d = mujoco.MjData(m)
    ids = make_ids(m)

    d.qpos[ids.cube_qadr:ids.cube_qadr + 3] = CUBE0
    d.qpos[ids.cube_qadr + 3:ids.cube_qadr + 7] = (1.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(m, d)
    for _ in range(int(0.8 / m.opt.timestep)):   # settle cube 0.8 s
        d.qfrc_applied[:] = 0.0
        mujoco.mj_step(m, d)

    cx, cy, cz = (float(v) for v in d.xpos[ids.cube])   # settled truth
    grasp_z = cz + 0.002                                 # pads at cube center
    print(f"cube settled=({cx:.3f} {cy:.3f} {cz:.3f}) grasp_z={grasp_z:.3f}")
    q_home = np.zeros(len(ALL))
    q_home[5] = GRIP_OPEN

    za1 = np.array([-1.0, 0.0, 0.4])
    za1 /= np.linalg.norm(za1)          # ~home orientation, fingers outward
    za2 = np.array([-0.5, 0.0, 0.85])
    za2 /= np.linalg.norm(za2)          # fingers tilting down over the cube

    samples, place = None, None
    for cand in PLACE_CANDIDATES:
        goals = [
            # Approach is a chain of SHORT joint hops with the gripper axis
            # rolling over gradually: a single home->pre sweep dips through
            # the cube and bats it 92 cm away. Transit hops put position
            # first (rot_w<1); only 预抓 insists on exact fingers-down.
            ("上空1", (cx + 0.10, cy, 0.16), GRIP_OPEN, 100, "joint", za1, 0.3),
            # transit hops are CARTESIAN: the collision filter only exempts arm
            # links -- the finger geoms still collide, and a joint-space arc
            # sweeps the fingers through the cube (flung 1.4m). Straight tip
            # lines between these waypoints stay at z>=0.069, above the cube.
            ("上空2", (cx + 0.02, cy, 0.11), GRIP_OPEN, 100, "cart", za2, 0.5),
            ("预抓", (cx, cy, PRE_H), GRIP_OPEN, 200, "cart", Z_UP, 1.0),
            ("下探", (cx, cy, grasp_z), GRIP_OPEN, 150, "cart", Z_UP, 1.0),
            ("闭爪", (cx, cy, grasp_z), GRIP_CLOSE, 500, "cart", Z_UP, 1.0),
            ("抬起", (cx, cy, LIFT_H), GRIP_CLOSE, 150, "cart", Z_UP, 1.0),
            ("平移", (cand[0], cand[1], LIFT_H), GRIP_CLOSE, 150, "cart", Z_UP, 1.0),
            ("落下", (cand[0], cand[1], grasp_z), GRIP_CLOSE, 150, "cart", Z_UP, 1.0),
            ("开爪", (cand[0], cand[1], grasp_z), GRIP_OPEN, 400, "cart", Z_UP, 1.0),
            ("复位", (cand[0], cand[1], LIFT_H), GRIP_OPEN, 150, "cart", Z_UP, 1.0),
        ]
        print(f"\n=== 规划 place={cand} ===", flush=True)
        samples = plan(m, d, ids, goals, q_home)
        if samples is not None:
            place = cand
            break
    if samples is None:
        print("所有 place 候选规划失败, 臂未动。")
        sys.exit(1)
    print(f"规划完成 {len(samples)} 点, place={place}。")
    if args.check:
        print("--check: 规划通过, 不动臂。")
        sys.exit(0)

    viewer = None
    if args.gui:
        viewer = mujoco.viewer.launch_passive(m, d)

    print(f"cube start={np.round(d.xpos[ids.cube], 3)}", flush=True)
    # planning left d.qpos at the last solved waypoint (复位-end); execute()
    # reads q_from from d.qpos, so without this reset the first joint-walk
    # starts from the far end of the workspace and sweeps across the cube.
    d.qpos[ids.qadr] = q_home
    mujoco.mj_forward(m, d)
    max_z = execute(m, d, ids, samples, viewer, place)
    final = d.xpos[ids.cube]

    ok_lift = max_z > 0.04
    ok_place = (abs(final[0] - place[0]) < 0.06
                and abs(final[1] - place[1]) < 0.06 and final[2] < 0.06)
    print(f"\n抬升峰值 z={max_z:.3f}  末位 cube={np.round(final, 3)}")
    print(f"抓起 {'PASS' if ok_lift else 'FAIL'}  "
          f"放置 {'PASS' if ok_place else 'FAIL'}")

    if viewer is not None:
        print("图形模式: 看完关窗即退 (已知退出段错误, 无硬件无害)")
        q_hold = samples[-1]["q"]            # zero torque would drop the arm
        while viewer.is_running():
            t0 = time.time()
            servo(m, d, q_hold, ids)
            sync(viewer, t0)
    sys.exit(0 if (ok_lift and ok_place) else 1)


if __name__ == "__main__":
    main()
