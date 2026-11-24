"""Interactive viewer for the SO-101 with real mesh geometry (official URDF).
Joints sweep via direct qpos animation (URDF has no actuators)."""
import math
import time

import mujoco
import mujoco.viewer

URDF = "D:/sim2sim-soarm101/assets/so101_mesh/so101_scene.xml"
model = mujoco.MjModel.from_xml_path(URDF)
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = [0, 0, 0.2]
    viewer.cam.distance = 0.9
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -20
    t0 = time.time()
    while viewer.is_running():
        t = time.time() - t0
        for j in range(model.njnt):
            lo, hi = model.jnt_range[j]
            mid = (lo + hi) / 2
            amp = (hi - lo) / 2 * 0.35
            data.qpos[model.jnt_qposadr[j]] = mid + amp * ((-1) ** j) * math.sin(t * 0.5 + j)
        mujoco.mj_forward(model, data)
        viewer.sync()
        time.sleep(1 / 60)
