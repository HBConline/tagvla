"""Render the sim home pose (all q=0, gripper half-open) to settle the
wrist_roll zero reference: what the fingers actually look like at roll=0."""
import mujoco
import numpy as np

from pick_place_demo import load_scene, make_ids, ALL

m = load_scene()
d = mujoco.MjData(m)
ids = make_ids(m)

d.qpos[ids.qadr] = [0, 0, 0, 0, 0, 0.7]
mujoco.mj_forward(m, d)

r = mujoco.Renderer(m, height=480, width=480)
cam = mujoco.MjvCamera()

views = {
    "front": dict(lookat=[0.15, 0, 0.15], azimuth=90, elevation=-15, distance=0.45),
    "side": dict(lookat=[0.15, 0, 0.15], azimuth=0, elevation=-15, distance=0.45),
    "top": dict(lookat=[0.15, 0, 0.15], azimuth=90, elevation=-89, distance=0.45),
    "gripclose": dict(lookat=[0.0, 0.0, 0.28], azimuth=60, elevation=-30, distance=0.22),
}
for name, v in views.items():
    cam.lookat[:] = v["lookat"]
    cam.azimuth, cam.elevation, cam.distance = v["azimuth"], v["elevation"], v["distance"]
    r.update_scene(d, cam)
    img = r.render()
    out = f"C:/Users/HBC/.claude/jobs/55445a50/tmp/home_roll_{name}.png"
    import PIL.Image
    PIL.Image.fromarray(img).save(out)
    print("saved", out)
