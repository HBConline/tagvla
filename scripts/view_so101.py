"""Interactive MuJoCo viewer for the SO-101 scene (plan stage 0 inspection).

Holds the arm at the home pose via the fitted servo model so it does not
collapse; the cube rests on the table. Mouse: left-drag orbit, wheel zoom,
right-drag pan. Close the window to exit.

  python scripts/view_so101.py [scene.xml]
"""
import sys
from pathlib import Path

import mujoco
import mujoco.viewer

sys.path.insert(0, str(Path(__file__).parent))
import servo_model

SCENE = "assets/so101_mesh/so101_scene.xml"


def main():
    scene = sys.argv[1] if len(sys.argv) > 1 else SCENE
    m = mujoco.MjModel.from_xml_path(scene)
    d = mujoco.MjData(m)
    servo_model.attach(m, d)  # ctrl defaults to 0 = home (ticks 2048)
    mujoco.mj_forward(m, d)
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            mujoco.mj_step(m, d)
            viewer.sync()


if __name__ == "__main__":
    main()
