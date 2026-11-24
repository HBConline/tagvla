"""Convert official SO-101 URDF to editable MJCF, then restyle:
white arm, checker-grid floor, proper lights."""
import re

import mujoco

SRC = "D:/sim2sim-soarm101/assets/so101_mesh/so101_new_calib.urdf"
OUT = "D:/sim2sim-soarm101/assets/so101_mesh/so101_scene.xml"

# 1. URDF -> MJCF via the compiler's own XML serializer
model = mujoco.MjModel.from_xml_path(SRC)
mujoco.mj_saveLastXML(OUT, model)
xml = open(OUT, encoding="utf-8").read()

# 2. all geoms white (clay look)
xml = re.sub(r'rgba="[^"]*"', 'rgba="0.92 0.92 0.92 1"', xml)

# 3. checker-grid floor + lights
add = '''
    <light pos="0 0 1.5" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>
    <light pos="1 -1 1.2" dir="-1 1 -1" diffuse="0.35 0.35 0.35"/>
    <geom name="floor" type="plane" size="3 3 0.1" material="grid_mat"/>'''
xml = xml.replace("<worldbody>", "<worldbody>" + add, 1)
xml = xml.replace("<asset>", '''<asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.22 0.24 0.27" rgb2="0.32 0.35 0.39"/>
    <material name="grid_mat" texture="grid_tex" texrepeat="10 10" reflectance="0.15"/>''', 1)

open(OUT, "w", encoding="utf-8").write(xml)
print("saved", OUT)

# 4. verify + render preview
m = mujoco.MjModel.from_xml_path(OUT)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
from PIL import Image

r = mujoco.Renderer(m, height=480, width=640)
cam = mujoco.MjvCamera()
cam.lookat[:] = [0, 0, 0.15]
cam.distance = 0.85
cam.azimuth = 135
cam.elevation = -22
r.update_scene(d, camera=cam)
img = r.render()
print("render: mean=%.1f max=%d" % (img.mean(), img.max()))
Image.fromarray(img).save("D:/sim2sim-soarm101/assets/so101_white_preview.png")
print("preview saved")
