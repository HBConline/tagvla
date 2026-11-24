"""Real SO-101 -> MuJoCo live mirror. Read-only serial: torque stays OFF,
move the physical arm by hand and watch the sim follow.

Per-joint SIGN/OFFSET below are first-guess values (servo center = 2048).
If a joint mirrors the wrong way or starts at a wrong angle, tune that line.
"""
import math
import time

import mujoco
import mujoco.viewer
import scservo_sdk as sms

PORT, BAUD = "COM4", 1_000_000
REG_PRESENT_POS = 56
RAD_PER_TICK = 2 * math.pi / 4096

# servo id -> (joint index, sign, offset ticks)
JOINTS = {
    1: (0, 1, 2048),   # shoulder_pan
    2: (1, 1, 2048),   # shoulder_lift
    3: (2, 1, 2048),   # elbow_flex
    4: (3, 1, 2048),   # wrist_flex
    5: (4, 1, 2048),   # wrist_roll
    6: (5, 1, 2048),   # gripper
}

model = mujoco.MjModel.from_xml_path("D:/sim2sim-soarm101/assets/so101_mesh/so101_scene.xml")
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

port = sms.PortHandler(PORT)
packet = sms.PacketHandler(0)  # SCS protocol end, same as probe_servos.py
assert port.openPort(), f"cannot open {PORT}"
assert port.setBaudRate(BAUD), f"cannot set baud {BAUD}"
print(f"mirroring {PORT} -> MuJoCo (torque OFF, move arm by hand)")

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0, 0, 0.15]
    viewer.cam.distance = 0.85
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -22
    t0 = time.time()
    while viewer.is_running():
        for sid, (j, sign, offset) in JOINTS.items():
            pos, result, _ = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
            if result != sms.COMM_SUCCESS:
                continue
            angle = sign * (pos - offset) * RAD_PER_TICK
            name = ["shoulder_pan", "shoulder_lift", "elbow_flex",
                    "wrist_flex", "wrist_roll", "gripper"][j]
            lo, hi = model.joint(name).range
            data.qpos[model.joint(name).qposadr[0]] = min(max(angle, lo), hi)
        mujoco.mj_forward(model, data)
        viewer.sync()
        if time.time() - t0 > 2:
            t0 = time.time()
            print("raw:", {sid: packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)[0] for sid in JOINTS})
        time.sleep(1 / 60)

port.closePort()
