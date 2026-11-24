"""Silhouette-IoU camera + joint-sign fitting (plan stage 0).

The hand-made feature correspondences were unreliable (blurry cam0, ambiguous
part identification). This fits the camera (pos, az, el, fovy) and the joint
sign combo directly by maximizing silhouette IoU between the real capture and
a low-res MuJoCo render. The real arm segments cleanly as white-on-blue-wall.

  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/sil_match.py --check
  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/sil_match.py
"""
import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

sys.path.insert(0, "scripts")
from align_cam import set_fovy, free_cam  # noqa: E402

SCENE = "assets/so101_mesh/so101_scene.xml"
OUT = Path("data/cam_align")
TICKS_POSE1 = [2027, 801, 3033, 2901, 1962, 1852]
# (id2 id3 id4 id5) sign combos that give a tall arm at pose1 (sign grid)
COMBOS = [("++-+", (1, 1, -1, 1)), ("++--", (1, 1, -1, -1)),
          ("-+++", (-1, 1, 1, 1)), ("-++-", (-1, 1, 1, -1))]
HIDE = ["floor", "wall", "backdrop", "axis_x", "axis_y", "axis_z",
        "red_cube_geom"]
LOW = (160, 120)  # IoU resolution


def real_mask(path, box, check_out=None, keep_frac=0.0):
    """White-arm silhouette: low saturation + bright. keep_frac=0 keeps only
    the largest component; >0 keeps every component >= frac * largest (black
    motors split the arm into several white chunks at some poses)."""
    im = Image.open(path).convert("RGB")
    a = np.asarray(im, float) / 255.0
    mx, mn = a.max(2), a.min(2)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    white = (s < 0.08) & (mx > 0.84)
    region = np.zeros(white.shape, bool)
    region[box[1]:box[3], box[0]:box[2]] = True
    m = white & region
    m = ndimage.binary_closing(m, np.ones((3, 3)), iterations=1)
    lab, n = ndimage.label(m)
    if n == 0:
        raise SystemExit("no component")
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    if keep_frac > 0:
        keep = np.zeros(n + 1, bool)
        keep[1:] = sizes >= keep_frac * sizes.max()
        m = keep[lab]
    else:
        m = lab == (int(np.argmax(sizes)) + 1)
    m = ndimage.binary_fill_holes(m)
    if check_out:
        vis = np.asarray(im).copy()
        vis[m] = (255, 0, 255)
        Image.fromarray(vis).save(check_out)
        print("saved", check_out)
    return m


def down(m):
    return np.asarray(Image.fromarray((m * 255).astype("uint8")).resize(
        LOW, Image.BOX), float) > 127


class Fitter:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(SCENE)
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, height=LOW[1], width=LOW[0])
        # hide everything that is not arm/base
        for name in HIDE:
            gid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid >= 0:
                self.m.geom_rgba[gid, 3] = 0.0

    def set_pose_signed(self, ticks, signs):
        from align_cam import (GRIPPER_CLOSED, GRIPPER_OPEN, GRIPPER_RANGE,
                               JOINTS, RAD_PER_TICK, SIGN, OFFSET)
        for i, (name, t) in enumerate(zip(JOINTS, ticks)):
            adr = self.m.joint(name).qposadr[0]
            if name == "gripper":
                frac = (t - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED)
                self.d.qpos[adr] = frac * GRIPPER_RANGE
            else:
                s = signs[i - 1] if 0 < i < 5 else SIGN[i]
                off = OFFSET[i]
                self.d.qpos[adr] = s * (t - off) * RAD_PER_TICK
        mujoco.mj_forward(self.m, self.d)

    def mask(self, x):
        px, py, pz, az, el, fovy = x
        lookat = (px + math.cos(math.radians(el)) * math.cos(math.radians(az)),
                  py + math.cos(math.radians(el)) * math.sin(math.radians(az)),
                  pz + math.sin(math.radians(el)))
        spec = dict(lookat=lookat, azimuth=az, elevation=el, distance=1.0,
                    fovy=fovy)
        self.r.update_scene(self.d, camera=free_cam(spec))
        set_fovy(self.r._scene, fovy)
        img = self.r.render()
        return img.max(2) > 30

    def close(self):
        self.r.close()


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / max(union, 1)


# refine winners 2026-11-02 (from coarse grid + Nelder-Mead)
STARTS = {
    "++-+": (-0.803, -0.191, 1.004, 8.286, -45.994, 17.43),
    "++--": (-0.786, -0.206, 1.01, 9.341, -46.594, 17.361),
    "-+++": (-0.791, -0.05, 0.645, 0.0, -34.559, 17.261),
    "-++-": (-0.84, -0.058, 0.656, -0.0, -33.522, 17.226),
}
BOUNDS = [(-1.4, 0.0), (-0.6, 0.3), (0.4, 1.6), (-45.0, 45.0),
          (-85.0, -5.0), (6.0, 70.0)]


def refine(fitter, real_s, x0, label):
    from scipy.optimize import minimize

    def neg(x):
        for v, (lo, hi) in zip(x, BOUNDS):
            if v < lo or v > hi:
                return 1.0  # hard wall
        return -iou(fitter.mask(tuple(x)), real_s)

    res = minimize(neg, x0, method="Nelder-Mead",
                   options=dict(maxfev=1500, xatol=0.02, fatol=0.002))
    print(label, "refine IoU", round(-res.fun, 3), "at",
          np.round(res.x, 3).tolist(), "fev", res.nfev, flush=True)
    return -res.fun, tuple(res.x)


def overlay(real, sim_s, out):
    """red = real only, green = sim only, white = overlap."""
    h, w = real.shape
    sim_big = np.asarray(
        Image.fromarray((sim_s * 255).astype("uint8")).resize(
            (w, h), Image.NEAREST), float) > 127
    vis = np.zeros((h, w, 3), "uint8")
    vis[..., 0] = real * 255
    vis[..., 1] = sim_big * 255
    Image.fromarray(vis).save(out)
    print("saved", out)


HOME_TICKS = [2031, 2068, 2192, 2102, 2071, 1838]
JOINT_CONF = [  # (real file, box, keep_frac, ticks) -- two-pose joint fit
    ("data/cam_align/pose1_cam2.png", (165, 0, 300, 470), 0.0,
     [2027, 801, 3033, 2901, 1962, 1852]),
    ("data/cam_align/home_overhead.png", (150, 0, 320, 470), 0.3,
     [2031, 2068, 2192, 2102, 2071, 1838]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--refine", action="store_true",
                    help="Nelder-Mead from STARTS per combo, save overlays")
    ap.add_argument("--joint", action="store_true",
                    help="refine on pose1+home jointly (breaks degeneracy)")
    ap.add_argument("--real", default="data/cam_align/pose1_cam2.png")
    ap.add_argument("--box", default="165,0,300,470")
    ap.add_argument("--low", type=int, default=160, help="IoU width px")
    args = ap.parse_args()
    global LOW
    LOW = (args.low, args.low * 3 // 4)
    box = tuple(int(v) for v in args.box.split(","))
    real = real_mask(args.real, box,
                     OUT / ("sil_check_" + Path(args.real).stem + ".png"))
    real_s = down(real)
    if args.check:
        return

    fitter = Fitter()
    if args.joint:
        reals = []
        for f, b, kf, ticks in JOINT_CONF:
            m_ = real_mask(f, b, OUT / ("sil_check_" + Path(f).stem + ".png"),
                           keep_frac=kf)
            reals.append((down(m_), m_, ticks, f))
        best = {}
        for label, signs in COMBOS:
            def neg(x, signs=signs):
                for v, (lo, hi) in zip(x, BOUNDS):
                    if v < lo or v > hi:
                        return 1.0
                tot = 0.0
                for real_s_, _rm, ticks, _f in reals:
                    fitter.set_pose_signed(ticks, signs)
                    tot += iou(fitter.mask(tuple(x)), real_s_)
                return -tot / len(reals)

            from scipy.optimize import minimize
            res = minimize(neg, STARTS[label], method="Nelder-Mead",
                           options=dict(maxfev=3000, xatol=0.02, fatol=0.001))
            print(label, "joint IoU", round(-res.fun, 3), "at",
                  np.round(res.x, 3).tolist(), "fev", res.nfev, flush=True)
            best[label] = (-res.fun, tuple(res.x))
        label = max(best, key=lambda k: best[k][0])
        x = best[label][1]
        for real_s_, real_m_, ticks, f in reals:
            fitter.set_pose_signed(ticks, dict(COMBOS)[label])
            overlay(real_m_, fitter.mask(x),
                    OUT / f"sil_joint_{Path(f).stem}_{label.replace('+', 'p').replace('-', 'm')}.png")
        fitter.close()
        print("BEST:", label, best[label])
        return
    if args.refine:
        best = {}
        for label, signs in COMBOS:
            fitter.set_pose_signed(TICKS_POSE1, signs)
            best[label] = refine(fitter, real_s, STARTS[label], label)
        label = max(best, key=lambda k: best[k][0])
        fitter.set_pose_signed(TICKS_POSE1, dict(COMBOS)[label])
        overlay(real, fitter.mask(best[label][1]),
                OUT / f"sil_fit_{label.replace('+', 'p').replace('-', 'm')}.png")
        fitter.close()
        print("BEST:", label, best[label])
        return
    # coarse grid around the stale f11 fit, wide enough for the ~120px shift
    best = {}
    for label, signs in COMBOS:
        fitter.set_pose_signed(TICKS_POSE1, signs)  # (id2..id5), id1/id6 fixed +
        bb = None
        for px in (-0.75, -0.6, -0.45, -0.3):
            for py in (-0.35, -0.2, -0.05):
                for pz in (0.65, 0.85, 1.0):
                    for az in (-25, -10, 0, 10, 25):
                        for el in (-66, -56, -46, -36, -26):
                            for fovy in (16, 25, 35, 50):
                                v = iou(fitter.mask((px, py, pz, az, el, fovy)),
                                        real_s)
                                if bb is None or v > bb[0]:
                                    bb = (v, (px, py, pz, az, el, fovy))
        best[label] = bb
        print(label, "coarse IoU", round(bb[0], 3), "at",
              np.round(bb[1], 2).tolist(), flush=True)
    fitter.close()
    print("BEST:", max(best.items(), key=lambda kv: kv[1][0])[0])


if __name__ == "__main__":
    main()
