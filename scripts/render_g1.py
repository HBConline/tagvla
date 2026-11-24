"""Offscreen full-body render of a menagerie scene.

Usage: python -I -u scripts/render_g1.py <scene.xml> <out.png> [cam_dist] [cam_azimuth] [cam_elevation]
Camera looks at (0, 0, height*0.5) where height estimated from keyframe.
"""
import sys

import mujoco
import numpy as np

xml = sys.argv[1]
out = sys.argv[2]
dist = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
azim = float(sys.argv[4]) if len(sys.argv) > 4 else 135.0
elev = float(sys.argv[5]) if len(sys.argv) > 5 else -15.0
lx, ly, lz = (float(v) for v in sys.argv[6:9]) if len(sys.argv) > 8 else (None, None, None)

model = mujoco.MjModel.from_xml_path(xml)
data = mujoco.MjData(model)
if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

# estimate body height: max z of all body positions + margin
zmax = float(np.max(data.xpos[:, 2]))
if lx is not None:
    lookat = np.array([lx, ly, lz])
else:
    lookat = np.array([0.0, 0.0, zmax * 0.5])

cam = mujoco.MjvCamera()
cam.lookat[:] = lookat
cam.distance = dist
cam.azimuth = azim
cam.elevation = elev

model.vis.global_.offwidth = 1920
model.vis.global_.offheight = 1920
renderer = mujoco.Renderer(model, height=1080, width=1080)
renderer.update_scene(data, camera=cam)
img = renderer.render()

try:
    from PIL import Image
    Image.fromarray(img).save(out)
except ImportError:
    import imageio.v3 as iio
    iio.imwrite(out, img)
print("saved", out, "zmax", round(zmax, 3), "dist", dist)
