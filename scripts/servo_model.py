"""STS3215-style servo model for MuJoCo (see docs/sim_pretrain_finetune_plan.md).

Why not builtin <position>: bare spring + force clip chatters (limit cycle),
and a naive explicit velocity loop is unstable on tiny wrist inertias
(kv*dt/J >> 1). Real servos stream a speed-limited target and run stiff
position control with gravity compensation.

Per step, for each actuated joint:
    target += clip(goal - target, +/-vmax*dt)      # speed-limited slew
    tau     = clip(kp*(target - q) + qfrc_bias, +/-tmax)   # gravity comp
    dof damping provides the velocity term implicitly (unconditionally stable)

Scene requirement: <motor gear="0"> actuators; ctrl[k] = goal position (rad).
The callback does everything; the transmission does nothing.

Defaults fitted to real SO-101 step data (200-tick step: rise 160-210 ms,
overshoot <=8%, sse <=16 ticks). Per-joint dof damping is computed from the
mass matrix diag at init: kv = damp_scale * 2*sqrt(kp*J).
"""
import math

ARM = dict(kp=30.0, vmax=2.5, tmax=1.5, damp_scale=0.8)
GRIPPER = dict(kp=8.0, vmax=2.0, tmax=0.5, damp_scale=1.0)
GRIPPER_JOINT = "gripper"

_handle = None  # keep callback alive (MjModel is a frozen struct)


def attach(model, data, arm=None, gripper=None):
    """Install servo callback + implicit dof damping. Returns the callback."""
    import mujoco

    arm = dict(ARM, **(arm or {}))
    gripper = dict(GRIPPER, **(gripper or {}))

    # per-joint bookkeeping in actuator order == ctrl order
    joints = []  # (qposadr, dofadr, params, target)
    for k in range(model.nu):
        jid = model.actuator_trnid[k, 0]
        joints.append([model.jnt_qposadr[jid], model.jnt_dofadr[jid],
                       gripper if model.joint(jid).name == GRIPPER_JOINT else arm,
                       0.0])

    # small-inertia joints (wrist_roll, gripper) need fine integration: the
    # explicit P term blows up when kp*dt^2/J > 2 (jitter at rest)
    model.opt.timestep = min(model.opt.timestep, 0.0005)

    # implicit damping from mass-matrix diag at current pose: kv = s*2*sqrt(kp*J)
    # never LOWER existing damping (the gripper's damping="2" anti-jitter fix)
    import numpy as np

    mujoco.mj_forward(model, data)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, M)
    for _, dadr, p, _ in joints:
        J = max(float(M[dadr, dadr]), 1e-6)
        kv = p["damp_scale"] * 2.0 * math.sqrt(p["kp"] * J)
        model.dof_damping[dadr] = max(float(model.dof_damping[dadr]), kv)

    dt = model.opt.timestep

    def ctrl_cb(m, d):
        if m.nu != len(joints):
            return  # stale callback against a different model
        for k, (qadr, dadr, p, tgt) in enumerate(joints):
            goal = d.ctrl[k]
            step = p["vmax"] * dt
            delta = goal - tgt
            if delta > step:
                tgt += step
            elif delta < -step:
                tgt -= step
            else:
                tgt = goal
            joints[k][3] = tgt
            tau = p["kp"] * (tgt - d.qpos[qadr]) + d.qfrc_bias[dadr]
            if tau > p["tmax"]:
                tau = p["tmax"]
            elif tau < -p["tmax"]:
                tau = -p["tmax"]
            d.qfrc_applied[dadr] = tau

    global _handle
    _handle = ctrl_cb
    mujoco.set_mjcb_control(ctrl_cb)
    return ctrl_cb
