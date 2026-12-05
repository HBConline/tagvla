"""Hero-grade MuJoCo figure renders: 2x supersampling, 4x MSAA,
relit scene, object-centred crops, unified banner style."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_dodeca_sim as E  # noqa: E402
from collect_dodeca_demos import (  # noqa: E402
    COLORS, _sample_box, make_task, _sample_desktop,
)

OUT = ROOT / "paper" / "figures"
FONT = cv2.FONT_HERSHEY_SIMPLEX
BLUE_BGR = (178, 114, 0)    # #0072B2
VERM_BGR = (0, 94, 213)     # #D55E00
SCALE = 2                   # supersampling factor


def banner(img, text, accent=BLUE_BGR):
    out = img.copy()
    h, w = out.shape[:2]
    strip = max(40, int(h * 0.10))
    cv2.rectangle(out, (0, 0), (w, strip), (252, 252, 252), -1)
    cv2.rectangle(out, (0, 0), (7, strip), accent, -1)
    scale = strip / 44
    cv2.putText(out, text, (18, int(strip * 0.70)), FONT, scale,
                (24, 24, 24), max(2, int(scale * 1.7)), cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (w - 1, out.shape[0] - 1), (205, 205, 205), 2)
    return out


def grade(img):
    """Mild cinematic grade: contrast + slight saturation lift."""
    x = img.astype(np.float32)
    x = (x - 127.5) * 1.07 + 127.5
    hsv = cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = np.clip(s.astype(np.float32) * 1.12, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)
    return out


def make_hero_renderer():
    sim, renderer = E._make_sim_renderer()
    # 2x resolution for supersampling
    renderer.close()
    import mujoco
    m, d = sim.model, sim.data
    renderer = mujoco.Renderer(m, height=E.CAM_H * SCALE, width=E.CAM_W * SCALE)
    # relight: brighter key + softer ambient, subtle fill
    m.light_diffuse[0] = 0.85
    m.light_ambient[0] = 0.45
    if m.nlight > 1:
        m.light_diffuse[1] = 0.35
        m.light_ambient[1] = 0.12
    return sim, renderer


def stage(sim, obj, color):
    if obj == "box":
        h = 0.018
        sim.activate(obj, box_half=(h, h, h), color=color)
    elif obj == "cyl":
        sim.activate(obj, cyl_r=0.016, cyl_h=0.036, color=color)
    else:
        sim.activate(obj, color=color)
    sim.set_box(0.16, -0.10, yaw=0.25)
    # place the object at a photogenic spot, clear of the gripper shadow
    sim.place(0.205, 0.035, 0.35)


def hero_crop(top, sim, size=520):
    """Crop a square around the object's projected overhead position."""
    d = sim.data
    obj = d.geom_xpos[sim.tag_geom] if hasattr(sim, "tag_geom") else None
    if obj is None:
        obj = d.xpos[sim.body]
    z_cam = max(0.45 - float(obj[2]), 1e-3)
    # policy-frame projection, scaled to the 2x render
    u = (E.POLICY_FX * float(obj[0]) / z_cam + E.POLICY_CX) * SCALE
    v = (E.POLICY_FY * float(obj[1]) / z_cam + E.POLICY_CY) * SCALE
    u = int(np.clip(u, size // 2, top.shape[1] - size // 2))
    v = int(np.clip(v, size // 2, top.shape[0] - size // 2))
    crop = top[v - size // 2: v + size // 2, u - size // 2: u + size // 2]
    return cv2.resize(crop, (640, 640), interpolation=cv2.INTER_AREA)


def main():
    sim, renderer = make_hero_renderer()
    picks = [("box", "red"), ("cyl", "blue"), ("prism", "green")]
    rows = []
    for obj, color in picks:
        stage(sim, obj, color)
        renderer.update_scene(sim.data, camera="overhead_cam")
        top2 = renderer.render()
        renderer.update_scene(sim.data, camera="wrist_cam")
        wrist2 = renderer.render()
        hero = grade(hero_crop(top2, sim))
        # wrist: centre-square crop then resize (gripper + object context)
        wh = wrist2.shape[0]
        ws = min(wrist2.shape[:2])
        wy = (wrist2.shape[0] - ws) // 2
        wx = (wrist2.shape[1] - ws) // 2
        wrist = grade(cv2.resize(wrist2[wy:wy + ws, wx:wx + ws],
                                 (640, 640), interpolation=cv2.INTER_AREA))
        rows.append(np.hstack([
            banner(hero, f"{obj} / {color}   overhead", BLUE_BGR),
            banner(wrist, f"{obj} / {color}   wrist", BLUE_BGR),
        ]))
    montage = np.vstack(rows)
    cv2.imwrite(str(OUT / "fig_data.png"),
                montage,
                [cv2.IMWRITE_PNG_COMPRESSION, 3])
    print("fig_data hero", montage.shape)

    # degrade demo on the red box hero
    stage(sim, "box", "red")
    renderer.update_scene(sim.data, camera="overhead_cam")
    top2 = renderer.render()
    hero = grade(hero_crop(top2, sim))
    nrng = np.random.default_rng(7 ^ 0x5EED)
    # perturb works in policy-frame space; emulate on hero by resizing down/up
    small = cv2.resize(hero, (E.CAM_W, E.CAM_H), interpolation=cv2.INTER_AREA)
    deg_small = E._perturb(small, nrng)
    deg = cv2.resize(deg_small, (640, 640), interpolation=cv2.INTER_CUBIC)
    pair = np.hstack([
        banner(hero, "A   clean simulation render", BLUE_BGR),
        banner(deg, "B   degraded: contrast x0.75, brightness x0.55, noise s=15",
               VERM_BGR),
    ])
    cv2.imwrite(str(OUT / "fig_degrade_demo.png"),
                pair,
                [cv2.IMWRITE_PNG_COMPRESSION, 3])
    print("fig_degrade_demo hero", pair.shape)
    renderer.close()


if __name__ == "__main__":
    main()
