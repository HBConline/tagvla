"""Standalone grip retention test (no ROS2): reproduce pick-place grasp failure.

Mimics so101_mujoco_win.py control exactly: arm joints lock-follow (teleport
qpos, zero qvel), gripper via real position actuator. For each object:
open -> teleport to IK grasp -> ramp close -> settle -> teleport to lift ->
check object held (rose with jaws, still near TCP).

Run: D:/Miniconda3/python.exe scripts/test_grip.py   (mujoco 3.17 lives there)
Exit 0 = all held; 1 = at least one failed (RED before fix).
Evidence printed per object: post-close displacement, gripper qpos, force,
lift result.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2" / "moveit"))
import ik_grasp  # noqa: E402  (loads scene itself; we load our own copy)

XML = str(ROOT / "assets" / "so101_mesh" / "so101_scene.xml")
ARM5 = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIP = "gripper"
GRIP_OPEN, GRIP_CLOSED = 1.2, 0.05
DT_STEPS = 25          # 50 ms control tick @ dt=0.002 (close_until_force rate)

# grasp tip z per object from ik chain test (ros2 smoke, worst_err=0)
OBJECTS = {
    "red_cube": dict(xy=(0.24, 0.00), gz=0.012),
    "banana": dict(xy=(0.24, 0.13), gz=0.012),
    "apple": dict(xy=(0.20, -0.14), gz=0.029),
    "cup":  dict(xy=(0.27, -0.06), gz=0.045),
}


def load():
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    return m, d


def ids(m):
    jids = [m.joint(n).id for n in ARM5 + (GRIP,)]
    qpos = [m.jnt_qposadr[j] for j in jids]
    dof = [m.jnt_dofadr[j] for j in jids]
    return qpos, dof, m.actuator("gripper_act").id


def lock_follow(m, d, q5, grip_ctrl, steps, qpos, dof, grip_act):
    """Teleport arm to q5 each substep (mujoco_win control), drive gripper."""
    for _ in range(steps):
        for j in range(5):
            d.qpos[qpos[j]] = q5[j]
            d.qvel[dof[j]] = 0.0
        d.ctrl[grip_act] = grip_ctrl
        mujoco.mj_step(m, d)


def solve_q5(xy, gz, roll_seed=0.0):
    warm = [0.0, -0.5, 1.0, -0.5, roll_seed]
    res = ik_grasp.solve(np.array([xy[0], xy[1], gz]), warm=warm)
    return res.x


def run_object(name, spec, verbose=True):
    m, d = load()
    qpos, dof, grip_act = ids(m)
    body = m.body(name)
    assert body.jntnum == 1, f"{name}: expected one free joint"
    oq = m.jnt_qposadr[body.jntadr[0]]

    xy, gz = spec["xy"], spec["gz"]
    q_grasp = solve_q5(xy, gz)
    q_lift = solve_q5(xy, min(gz + 0.08, 0.085))
    if verbose:
        print(f"{name}: q_grasp={np.round(q_grasp, 3)}")

    # open at spawn pose (home-ish), then move over object already open
    lock_follow(m, d, [0.0, -0.5, 1.0, -0.5, 0.0], GRIP_OPEN, 200, qpos, dof, grip_act)
    lock_follow(m, d, q_grasp, GRIP_OPEN, 200, qpos, dof, grip_act)
    obj_start = d.qpos[oq:oq + 3].copy()

    # close: ramp target like close_until_force (0.015 / 50ms tick)
    target = GRIP_OPEN
    for _ in range(int((GRIP_OPEN - GRIP_CLOSED) / 0.015) + 40):
        target = max(GRIP_CLOSED, target - 0.015)
        lock_follow(m, d, q_grasp, target, DT_STEPS, qpos, dof, grip_act)
    lock_follow(m, d, q_grasp, GRIP_CLOSED, 250, qpos, dof, grip_act)  # settle 0.5s

    grip_q = float(d.qpos[qpos[5]])
    force = float(d.actuator_force[grip_act])
    obj_mid = d.qpos[oq:oq + 3].copy()
    disp = float(np.linalg.norm(obj_mid - obj_start))

    # lift, keep gripping
    lock_follow(m, d, q_lift, GRIP_CLOSED, 500, qpos, dof, grip_act)
    obj_end = d.qpos[oq:oq + 3].copy()
    held = bool(obj_end[2] > obj_start[2] + 0.03
                and np.linalg.norm(obj_end[:2] - xy) < 0.08)
    if verbose:
        print(f"  close: disp={disp:.3f}m grip_q={grip_q:.3f} force={force:.3f} | "
              f"lift: z {obj_start[2]:.3f}->{obj_end[2]:.3f} "
              f"xy_err={np.linalg.norm(obj_end[:2] - xy):.3f} -> "
              f"{'HELD' if held else 'FAILED'}")
    return held


def main():
    results = {}
    for name, spec in OBJECTS.items():
        try:
            results[name] = run_object(name, spec)
        except Exception as e:  # noqa: BLE001 — evidence first
            print(f"{name}: ERROR {type(e).__name__}: {e}")
            results[name] = False
    print("\n== summary ==")
    for k, v in results.items():
        print(f"  {k}: {'HELD' if v else 'FAILED'}")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
