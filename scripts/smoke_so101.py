"""Smoke test: load the SO-100/101 arm MJCF from vendor/so101_sim and render it.
Free camera only (named-camera xyaxes path is a known black-render pitfall)."""
import mujoco
from PIL import Image

XML = "D:/sim2sim-soarm101/vendor/so101_sim/so101_sim/assets/so100/so100_arm.xml"

model = mujoco.MjModel.from_xml_path(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print(f"loaded: nbody={model.nbody} njnt={model.njnt} nu={model.nu} ngeom={model.ngeom}")
print("joints:", [model.joint(i).name for i in range(model.njnt)])
print("actuators:", [model.actuator(i).name for i in range(model.nu)])

renderer = mujoco.Renderer(model, height=480, width=640)
cam = mujoco.MjvCamera()
cam.lookat[:] = [0, 0, 0.25]
cam.distance = 0.9
cam.azimuth = 135
cam.elevation = -25
renderer.update_scene(data, camera=cam)
img = renderer.render()
print("render: mean=%.1f max=%d" % (img.mean(), img.max()))
Image.fromarray(img).save("D:/sim2sim-soarm101/assets/so101_smoke.png")
print("saved D:/sim2sim-soarm101/assets/so101_smoke.png")
