"""Make G1 wave hello.

Holds the stand keyframe through position actuators, then animates the right
arm: 0-1 s raise beside head, 1-6 s wave (shoulder_roll swing + wrist roll),
6-7 s back to stand. Phase schedule is driven by sim time (data.time).

Usage: python -I -u scripts/wave_g1.py <scene.xml>
"""
import math
import sys

import mujoco
import mujoco.viewer

xml = sys.argv[1]
model = mujoco.MjModel.from_xml_path(xml)
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

qadr = [model.jnt_qposadr[model.actuator_trnid[i][0]] for i in range(model.nu)]
stand = data.qpos.copy()


def jnt(name):
    return model.jnt_qposadr[model.joint(name).id]


WAVE_POSE = {
    "right_shoulder_pitch_joint": -2.2,
    "right_shoulder_roll_joint": -0.5,
    "right_elbow_joint": 1.2,
}


def target(t):
    q = stand.copy()
    if t <= 6.0:
        raise_amt = min(t / 1.0, 1.0)
    else:
        raise_amt = max((7.0 - t) / 1.0, 0.0)
    for name, val in WAVE_POSE.items():
        a = jnt(name)
        q[a] = stand[a] + (val - stand[a]) * raise_amt
    tw = max(t - 1.0, 0.0) * raise_amt
    q[jnt("right_shoulder_roll_joint")] += 0.35 * math.sin(2 * math.pi * 1.5 * tw)
    q[jnt("right_wrist_roll_joint")] += 0.4 * math.sin(2 * math.pi * 2.2 * tw)
    return q


viewer = mujoco.viewer.launch_passive(model, data)
print("wave timeline (sim time): 0-1 raise, 1-6 wave, 6-7 return", flush=True)
while viewer.is_running():
    q = target(data.time)
    for i in range(model.nu):
        data.ctrl[i] = q[qadr[i]]
    mujoco.mj_step(model, data)
    viewer.sync()
