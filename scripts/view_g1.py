"""Smoke-view any menagerie scene in the passive viewer.

Usage: python -u scripts/view_g1.py <path/to/scene.xml>
Prints model stats, keyframes, then opens the viewer. Physics runs so
the robot falls/stands per its actuators; Ctrl+C or window close to exit.
"""
import sys

import mujoco
import mujoco.viewer

xml = sys.argv[1]
model = mujoco.MjModel.from_xml_path(xml)
data = mujoco.MjData(model)

print("bodies", model.nbody, "joints", model.njnt, "actuators", model.nu, "geoms", model.ngeom)
print("nq", model.nq, "nv", model.nv, "keyframes", model.nkey)
for k in range(model.nkey):
    print("key", k, model.key(k).name)

if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)

viewer = mujoco.viewer.launch_passive(model, data)
while viewer.is_running():
    mujoco.mj_step(model, data)
    viewer.sync()
