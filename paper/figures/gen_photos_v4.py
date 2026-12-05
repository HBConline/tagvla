"""Hero photo figures v4: sharp, exposure-balanced, fully annotated.

Annotations per panel:
  (a)(b)(c) corner badge, camera name + resolution strip, object/color/Tag-id
  chip, AprilTag detection box with leader label on overhead views, and a
  parameter box on the degradation demo.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_dodeca_sim as E  # noqa: E402
from apriltag_pose import _get_detector, detect_faces  # noqa: E402
from collect_dodeca_demos import _sample_box  # noqa: E402

OUT = ROOT / "paper" / "figures"
FONT = cv2.FONT_HERSHEY_SIMPLEX
BLUE = (178, 114, 0)      # BGR #0072B2
VERM = (0, 94, 213)       # BGR #D55E00
INK = (26, 26, 26)
WHITE = (252, 252, 252)
SCALE = 2

TAG_IDS = {"box": 13, "cyl": 14, "prism": 15}


def tone_map(img, target_lo=18, target_hi=235):
    """Percentile stretch — fixes washed-out overhead / dark wrist."""
    x = img.astype(np.float32)
    lo = np.percentile(x, 1)
    hi = np.percentile(x, 99)
    if hi - lo < 10:
        return img
    x = (x - lo) / (hi - lo) * (target_hi - target_lo) + target_lo
    return np.clip(x, 0, 255).astype(np.uint8)


def sharpen(img, amount=0.55):
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def grade(img, contrast=1.06, sat=1.10):
    x = img.astype(np.float32)
    x = (x - 127.5) * contrast + 127.5
    x = np.clip(x, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = np.clip(s.astype(np.float32) * sat, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)


def badge(img, letter, color):
    """(a) round corner badge."""
    r = 26
    cv2.circle(img, (r + 8, r + 8), r, color, -1, cv2.LINE_AA)
    cv2.putText(img, letter, (r + 1, r + 17), FONT, 0.75, WHITE, 2, cv2.LINE_AA)


def top_strip(img, text):
    h, w = img.shape[:2]
    strip = max(44, int(h * 0.085))
    ov = img.copy()
    cv2.rectangle(ov, (0, 0), (w, strip), WHITE, -1)
    cv2.rectangle(ov, (0, 0), (7, strip), BLUE, -1)
    sc = strip / 46
    cv2.putText(ov, text, (18, int(strip * 0.70)), FONT, sc, INK,
                max(2, int(sc * 1.6)), cv2.LINE_AA)
    cv2.addWeighted(ov, 0.96, img, 0.04, 0, img)


def bottom_chip(img, text, color=BLUE):
    """Rounded info chip at bottom-left."""
    sc = 0.62
    (tw, th), _ = cv2.getTextSize(text, FONT, sc, 2)
    x0, y0 = 12, img.shape[0] - th - 26
    cv2.rectangle(img, (x0 - 6, y0 - 8), (x0 + tw + 14, y0 + th + 12),
                  WHITE, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x0 - 6, y0 - 8), (x0 + 2, y0 + th + 12),
                  color, -1, cv2.LINE_AA)
    cv2.putText(img, text, (x0 + 8, y0 + th), FONT, sc, INK, 2, cv2.LINE_AA)


def draw_tag_box(img, tag_id, color=BLUE, label=None):
    """Detect tag in frame; draw box + leader + label. Returns True if found."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dets = detect_faces(gray, _get_detector())
    det = next((d for d in dets if d.tag_id == tag_id), None)
    if det is None:
        return False
    pts = det.corners.astype(np.int32)
    cv2.polylines(img, [pts], True, color, 3, cv2.LINE_AA)
    c = pts.mean(axis=0).astype(int)
    # leader line to upper-right label
    lx, ly = min(c[0] + 90, img.shape[1] - 150), max(c[1] - 70, 55)
    cv2.line(img, (int(c[0]), int(c[1])), (lx + 10, ly + 12), color, 2, cv2.LINE_AA)
    txt = label or f"AprilTag id={tag_id}"
    (tw, th), _ = cv2.getTextSize(txt, FONT, 0.55, 2)
    cv2.rectangle(img, (lx - 4, ly - th - 6), (lx + tw + 8, ly + 10),
                  WHITE, -1, cv2.LINE_AA)
    cv2.putText(img, txt, (lx, ly), FONT, 0.55, color, 2, cv2.LINE_AA)
    return True


def param_box(img, lines, color=VERM):
    """Semi-transparent parameter card, top-right."""
    sc, lh = 0.5, 26
    w = max(cv2.getTextSize(t, FONT, sc, 2)[0][0] for t in lines) + 28
    h = lh * len(lines) + 16
    x0 = img.shape[1] - w - 12
    y0 = 52
    ov = img.copy()
    cv2.rectangle(ov, (x0, y0), (x0 + w, y0 + h), WHITE, -1, cv2.LINE_AA)
    cv2.rectangle(ov, (x0, y0), (x0 + w, y0 + h), color, 2, cv2.LINE_AA)
    for i, t in enumerate(lines):
        cv2.putText(ov, t, (x0 + 14, y0 + 24 + i * lh), FONT, sc,
                    color if i == 0 else INK, 2, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.95, img, 0.05, 0, img)


def make_hero_renderer():
    sim, renderer = E._make_sim_renderer()
    renderer.close()
    import mujoco
    m = sim.model
    renderer = mujoco.Renderer(m, height=E.CAM_H * SCALE, width=E.CAM_W * SCALE)
    m.light_diffuse[0] = 0.78
    m.light_ambient[0] = 0.42
    if m.nlight > 1:
        m.light_diffuse[1] = 0.38
        m.light_ambient[1] = 0.15
    return sim, renderer


def stage(sim, obj, color):
    if obj == "box":
        sim.activate(obj, box_half=(0.018, 0.018, 0.018), color=color)
    elif obj == "cyl":
        sim.activate(obj, cyl_r=0.016, cyl_h=0.036, color=color)
    else:
        sim.activate(obj, color=color)
    sim.set_box(0.16, -0.10, yaw=0.25)
    sim.place(0.205, 0.035, 0.35)


def hero_crop(top, sim, size=540):
    d = sim.data
    obj = d.geom_xpos[sim.tag_geom] if hasattr(sim, "tag_geom") else d.xpos[sim.body]
    z_cam = max(0.45 - float(obj[2]), 1e-3)
    u = (E.POLICY_FX * float(obj[0]) / z_cam + E.POLICY_CX) * SCALE
    v = (E.POLICY_FY * float(obj[1]) / z_cam + E.POLICY_CY) * SCALE
    u = int(np.clip(u, size // 2, top.shape[1] - size // 2))
    v = int(np.clip(v, size // 2, top.shape[0] - size // 2))
    crop = top[v - size // 2: v + size // 2, u - size // 2: u + size // 2]
    return cv2.resize(crop, (640, 640), interpolation=cv2.INTER_AREA)


def process(img, tag_id=None, letter=None, cam_label=None,
            obj_label=None, do_tag=True):
    x = tone_map(img)
    x = grade(x)
    x = sharpen(x, 0.6)
    if cam_label:
        top_strip(x, cam_label)
    if letter:
        badge(x, letter, BLUE)
    if obj_label:
        bottom_chip(x, obj_label, BLUE)
    if do_tag and tag_id is not None:
        # detection on the processed image (banner may overlap edges, ok)
        draw_tag_box(x, tag_id, BLUE)
    return x


def main():
    sim, renderer = make_hero_renderer()
    det = _get_detector()
    picks = [("box", "red"), ("cyl", "blue"), ("prism", "green")]
    letters = ["a", "b", "c"]
    rows = []
    for (obj, color), L in zip(picks, letters):
        stage(sim, obj, color)
        renderer.update_scene(sim.data, camera="overhead_cam")
        top2 = renderer.render()
        renderer.update_scene(sim.data, camera="wrist_cam")
        wrist2 = renderer.render()
        hero = hero_crop(top2, sim)
        tid = TAG_IDS[obj]
        top_panel = process(
            hero, tag_id=tid, letter=L,
            cam_label=f"({L}) overhead camera  640x480",
            obj_label=f"{obj} / {color}   tag id={tid}")
        # wrist: tone-map harder (it is the dark one)
        ws = min(wrist2.shape[:2])
        wy = (wrist2.shape[0] - ws) // 2
        wx = (wrist2.shape[1] - ws) // 2
        wrist = cv2.resize(wrist2[wy:wy + ws, wx:wx + ws], (640, 640),
                           interpolation=cv2.INTER_AREA)
        wrist = tone_map(wrist, 30, 235)
        wrist = grade(wrist)
        wrist = sharpen(wrist, 0.7)
        top_strip(wrist, f"({L}) wrist camera  640x480")
        badge(wrist, L, VERM)
        bottom_chip(wrist, "eye-in-hand view", VERM)
        rows.append(np.hstack([top_panel, wrist]))
    montage = np.vstack(rows)
    # outer frame
    cv2.rectangle(montage, (0, 0), (montage.shape[1] - 1, montage.shape[0] - 1),
                  (200, 200, 200), 3)
    cv2.imwrite(str(OUT / "fig_data.png"),
                montage,
                [cv2.IMWRITE_PNG_COMPRESSION, 3])
    print("fig_data v4", montage.shape)

    # ---- degrade demo ----
    stage(sim, "box", "red")
    renderer.update_scene(sim.data, camera="overhead_cam")
    top2 = renderer.render()
    hero = hero_crop(top2, sim)
    clean = process(hero, tag_id=13, letter="a",
                    cam_label="(a) clean simulation render",
                    obj_label="box / red   tag id=13")
    nrng = np.random.default_rng(7 ^ 0x5EED)
    small = cv2.resize(hero, (E.CAM_W, E.CAM_H), interpolation=cv2.INTER_AREA)
    deg_s = E._perturb(small, nrng)
    deg = cv2.resize(deg_s, (640, 640), interpolation=cv2.INTER_CUBIC)
    deg = sharpen(deg, 0.5)
    top_strip(deg, "(b) degraded sensor input")
    badge(deg, "b", VERM)
    param_box(deg, [
        "perturbation applied to every camera:",
        "contrast  x 0.75",
        "brightness x 0.55",
        "gaussian noise  sigma = 15",
    ], VERM)
    # tag box still attempted on degraded (may fail = honest)
    found = draw_tag_box(deg, 13, VERM, label="tag (may drop)")
    if not found:
        cv2.putText(deg, "tag detection lost", (16, 560), FONT, 0.6,
                    VERM, 2, cv2.LINE_AA)
    pair = np.hstack([clean, deg])
    cv2.rectangle(pair, (0, 0), (pair.shape[1] - 1, pair.shape[0] - 1),
                  (200, 200, 200), 3)
    cv2.imwrite(str(OUT / "fig_degrade_demo.png"),
                pair,
                [cv2.IMWRITE_PNG_COMPRESSION, 3])
    print("fig_degrade_demo v4", pair.shape, "tag_on_deg:", found)
    renderer.close()


if __name__ == "__main__":
    main()
