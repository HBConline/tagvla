"""Render q5 = 0 / +90 / -90 at the zombie home from the hand_cam default
view so 'clockwise on screen' can be mapped to a sign for the roll offset."""
import mujoco
import numpy as np
from PIL import Image

from pick_place_demo import load_scene, make_ids

m = load_scene()
d = mujoco.MjData(m)
ids = make_ids(m)

r = mujoco.Renderer(m, height=480, width=480)
cam = mujoco.MjvCamera()

tcp = np.array([0.392, -0.03, 0.236])
views = {
    "cam_az90": dict(lookat=tcp, azimuth=90.0, elevation=-45.0, distance=0.5),
    "cam_front": dict(lookat=tcp, azimuth=180.0, elevation=-20.0, distance=0.5),
}
for tag, v in views.items():
    cam.lookat[:] = v["lookat"]
    cam.azimuth, cam.elevation, cam.distance = v["azimuth"], v["elevation"], v["distance"]
    for q5, label in ((0.0, "q0"), (1.5708, "qpos"), (-1.5708, "qneg")):
        d.qpos[ids.qadr] = [0, 0, 0, 0, 0, q5]
        mujoco.mj_forward(m, d)
        r.update_scene(d, cam)
        img = r.render()
        out = f"C:/Users/HBC/.claude/jobs/55445a50/tmp/roll_{tag}_{label}.png"
        Image.fromarray(img).save(out)
        print("saved", out)
