"""Digital-twin mirror.
Real arm (torque OFF, move by hand) -> MuJoCo scene + simulated cameras.
Arm pose is kinematic (locked follow): sim is static until the real arm moves.
"""
import ctypes
import json
import math
import time

import cv2
import mujoco
import mujoco.viewer
import scservo_sdk as sms

PORT, BAUD = "COM4", 1_000_000
REG_PRESENT_POS = 56
RAD_PER_TICK = 2 * math.pi / 4096
CAM_W, CAM_H = 640, 480

# calibrated offsets/signs: run scripts/calibrate_zero.py once per setup
with open("D:/sim2sim-soarm101/assets/servo_calib.json", encoding="utf-8") as f:
    _calib = json.load(f)
JOINTS = {int(sid): (v["joint"], v["sign"], v["offset"]) for sid, v in _calib.items()}


def maximize_mujoco_window():
    """Best-effort: maximize the GLFW viewer window via win32."""
    user32 = ctypes.windll.user32
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_int, ctypes.c_int)

    def cb(hwnd, _):
        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        if "mujoco" in buf.value.lower():
            user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
            return False
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)


model = mujoco.MjModel.from_xml_path("D:/sim2sim-soarm101/assets/so101_mesh/so101_scene.xml")
data = mujoco.MjData(model)

port = sms.PortHandler(PORT)
packet = sms.PacketHandler(0)
assert port.openPort() and port.setBaudRate(BAUD), "serial open failed"


def read_targets():
    targets = {}
    for sid, (j, sign, offset) in JOINTS.items():
        pos, result, _ = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
        if result != sms.COMM_SUCCESS:
            continue
        angle = sign * (pos - offset) * RAD_PER_TICK
        lo, hi = model.jnt_range[j]
        targets[j] = min(max(angle, lo), hi)
    return targets


# start exactly at the real arm's pose: static until the real arm moves
for j, angle in read_targets().items():
    data.qpos[model.jnt_qposadr[j]] = angle
mujoco.mj_forward(model, data)

arm_dofs = [model.jnt_dofadr[j] for j in range(6)]

cam_renderer = mujoco.Renderer(model, height=CAM_H, width=CAM_W)
cam_ids = {name: model.camera(name).id for name in ("wrist_cam", "overhead_cam")}

print("mirroring: move the real arm by hand")
with mujoco.viewer.launch_passive(model, data) as viewer:
    maximize_mujoco_window()
    viewer.cam.lookat[:] = [0.15, 0, 0.1]
    viewer.cam.distance = 1.0
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -25
    first = True
    while viewer.is_running():
        targets = read_targets()
        for _ in range(8):  # ~realtime: 8 x 2ms per frame
            for j, angle in targets.items():
                data.qpos[model.jnt_qposadr[j]] = angle
                data.qvel[arm_dofs[j]] = 0.0  # locked: no ghost velocities
            mujoco.mj_step(model, data)
        viewer.sync()

        for name, cid in cam_ids.items():
            cam_renderer.update_scene(data, camera=cid)
            img = cam_renderer.render()
            win = f"sim {name}"
            cv2.imshow(win, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if first:
                cv2.resizeWindow(win, CAM_W, CAM_H)
        first = False
        cv2.waitKey(1)

cv2.destroyAllWindows()
port.closePort()
