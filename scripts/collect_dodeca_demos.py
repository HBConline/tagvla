"""Scripted pick-and-place demonstrations for the tagged dodecahedron.

Spec §4.3 (extended 2026-11-25 per user ruling): open-loop joint-space
interpolation home -> pre-grasp -> descend -> **close until the object is
between the jaws and weld it on contact (粘住)** -> lift -> carry to a
random place target -> lower -> **open jaws and release** -> settle ->
retreat home. Written as a LeRobot dataset with a clean
``observation.pose`` column (spec §5: no noise on write; noise/drop
augmentation happens on the training-read side in Task 5).

Per frame (50 Hz, every control tick):
  observation.state   6 joint positions rad (actual qpos)
  action              6 joint commands rad (what the interpolator commanded)
  observation.images.top / .wrist   640x480 RGB
  observation.pose    [x, y, z, visible] float32, visible always 1

Grasp convention (2026-11-25 user ruling): the jaws run the FULL
open -> closed ramp and squeeze-hold FIRST (闭合才能夹到 — visibly shut,
no sticking on first touch); only then does the honest gate
(``in_gripper`` position check AND ``jaws_touch`` contact check) pass and
the weld engage (gravcomp + TCP-frame carry) at GRIP_CLOSE. At the place
target the grip ramps open and the weld releases on the first open tick;
gravity settles the object. Pure physics-grasp squeeze stays stage-2
(measured 0/12 in a probe); this is the close-then-粘住 convention.
Gate failure / IK failure / NaN / place-miss aborts the episode: the
buffer is cleared and poses are re-sampled (pick xy ±5 cm around home,
place inside its own box, yaw uniform — spec §4.5), abort counted.

Desktop samples that would rest inside the red_cube or banana footprint are
rejected (penetration would fling objects during settle); unreachable IK
samples abort the same way. Both shrink the effective distribution slightly
(sanctioned builder reachability latitude, spec §6) and are disclosed in the
task report.

Usage:
  python scripts/collect_dodeca_demos.py --episodes 2 --out data/_pose_test
  python scripts/collect_dodeca_demos.py --episodes 300
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")  # torch/OpenMP idle spin
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # local dataset load, no hub

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_smolvla_so101 import CAM_H, CAM_W, HOME_TICKS, ticks_to_rad  # noqa: E402
from pick_place_demo import (  # noqa: E402
    ALL,
    GRIP_CLOSE,
    GRIP_OPEN,
    IK_POS_OK,
    IK_ROT_OK,
    Z_UP,
    live_tcp,
    multi_seed_ik,
    solve_ik,
    tip_pose,
)

from lerobot.configs.video import RGBEncoderConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

# h264 ultrafast: same encoder settings as record_web_so101 (libsvtav1 made
# episode saves take 10-30 s)
FAST_RGB = RGBEncoderConfig(vcodec="h264", crf=23, preset="ultrafast")

SCENE = ROOT / "assets" / "so101_mesh" / "dodeca_scene.xml"
DATA_ROOT = ROOT / "data"
TASK = "pick up the object"  # fallback; episodes use make_task()
RECORD_FPS = 50  # record every 50 Hz control tick (2026-11-27: higher temporal rate)
# policy-frame pinhole intrinsics (overhead_cam fovy=70 at 640x480)
POLICY_W, POLICY_H = 640, 480
POLICY_FY = 0.5 * POLICY_H / np.tan(np.deg2rad(70.0) / 2.0)
POLICY_FX = POLICY_FY
POLICY_CX, POLICY_CY = POLICY_W / 2.0, POLICY_H / 2.0
CTRL_HZ = 50.0
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]

# nominal settle point (rest-derive / jaw-offset only) + WIDE random spawn
# region (2026-11-26 user: 位置太单一 — expanded from ±6.5 cm to an
# L-shaped band, grid-probed reachable at rest/pre/carry heights):
#   x in [0.13, 0.26], y in [-0.01, 0.18], minus IK-unreachable corners
#   (y>0.165 always; x>0.215 when y>0.10; x>0.245 when y>0.05)
HOME_XY = (0.18, 0.06)
HOME_Z = 0.03
POSE_HALF = 0.065  # legacy nominal box (derive/jaw-offset); sampling below
SPAWN_X = (0.13, 0.26)
SPAWN_Y = (-0.01, 0.18)
GRASP_PRE_Z = 0.07          # pre-grasp TCP height (reachable across the box)
LIFT_TCP_ABOVE_REST = 0.06  # lift waypoint aim (spec gate keeps >= 5 cm)
LIFT_WAYPOINT_ABOVE = 0.055  # aim 5 mm over the 5 cm gate (see history)
CLOSE_MAX_TICKS = 250       # close until moving-jaw clamp (50 Hz, ~5 s cap)
CLOSE_HOLD_TICKS = 20       # squeeze-hold at the clamp after the weld
OPEN_RAMP_TICKS = 30        # gripper close->open ramp at place (release)
SEG_STEP = 0.03             # rad per 50 Hz tick (1.5 rad/s cap per joint)
SETTLE_TICKS = 150          # 0.3 s object settle after release
MAX_TRIES = 16              # abort+re-sample attempts per episode slot

# Drop box (2026-11-26 user ruling: ONLY dodeca + open box with AprilTag
# on its floor; task = place the dodeca INTO the box). Geometry must match
# merge_dodeca_scene.py / dodeca_scene.xml.
# box centre is RANDOM per episode inside this region (2026-11-26:
# 盒子也要随机位置). Chosen so the stowed arm (pan -1.3, chain in the
# upper-left quadrant) and the pick spawn box never project over it,
# and both carry (z~0.084) and drop (z~0.033) IK stay reachable.
# widened 2026-11-26 (user: 盒子也要随机): 8 x 7.5 cm band, was 4.5 x 6.
# 16/16 IK probes OK at carry(0.085) + drop(0.033); chain (x<=0.10) clear
# (footprint left edge 0.11 > 0.098); spawn band keeps >=0.091 clearance
# via _clear_of_box resampling.
BOX_XY_MIN = (0.165, -0.14)
BOX_XY_MAX = (0.245, -0.065)
BOX_OUTER_HALF = 0.055      # outer footprint half-width (11 cm box)
BOX_INNER_HALF = 0.05       # clear opening half-width (10 cm inner)
BOX_FLOOR_TOP = 0.005       # inner floor top z
# object rest on the box floor: derived at runtime (z_box_rest)
BOX_PLACE_JITTER = 0.015    # drop-point jitter inside the opening (m)
BOX_GATE_XY = 0.025         # in-box gate: centre within this chebyshev of
# BOX_XY (inner_half 0.05 - radius 0.031 = 0.019 legal; +wall-lean slack)
BOX_GATE_Z_ABOVE = 0.025    # z <= z_box_rest + this (not on the wall rim)
# box wall height 4 cm -> rim top 0.045; carry at lift_z (~0.084) puts the
# object bottom at ~0.053, clears the rim — z=0.11 was unreachable (IK)

SAMPLE_TRIES = 50

# object pool (2026-11-26 generalisation): one active per episode, the
# rest parked off-view (floor 3x3, camera sees only ~+-0.32 m).
# NO dodecahedron any more (user ruling): box / cylinder / prism only.
POOL = ("box", "cyl", "prism")
STASH = {
    "box": (1.45, 1.45),
    "cyl": (1.20, 1.20),
    "prism": (1.30, 1.45),
}
# random sizes (must stay graspable: any jaw-axis width <= 0.05 m < 0.055)
BOX_HALF_RANGE = (0.012, 0.023)     # cube when equal; brick when aspect != 1
CYL_R_RANGE = (0.015, 0.023)        # dia 3.0 - 4.6 cm
CYL_H_RANGE = (0.015, 0.024)        # height 3.0 - 4.8 cm

# colours (2026-11-26): name -> rgba; mutated on the body geom each episode
COLORS = {
    "red":    (0.85, 0.12, 0.08, 1.0),
    "yellow": (0.95, 0.85, 0.12, 1.0),
    "blue":   (0.15, 0.40, 0.85, 1.0),
    "green":  (0.15, 0.65, 0.25, 1.0),
    "white":  (0.94, 0.94, 0.96, 1.0),
    "orange": (0.92, 0.55, 0.10, 1.0),
}
COLOR_NAMES = tuple(COLORS)

# language templates (2026-11-26 item 3): {shape} x {color} x phrasing.
# The VLM grounds colour/shape words against the image — this is what
# enables "去夹取那个黄色的方块" at inference.
TASK_TEMPLATES = (
    "pick up the {color} {shape}",
    "grab the {color} {shape}",
    "place the {color} {shape} into the box",
    "put the {color} {shape} in the box",
    "drop the {color} {shape} in the container",
)
# shape word per pool entry; box family splits into cube/brick by aspect
SHAPE_WORD = {"box": "cube", "cyl": "cylinder", "prism": "prism"}

# top-tag half-extent — MUST match merge POOL_TAG_HALF (detection uses it)
POOL_TAG_HALF = 0.011
POOL_TAG_S_M = 2 * POOL_TAG_HALF          # full side 0.022 m
POOL_TAG_BORDER_FRAC = 8.0 / 10.0         # black border of the 10x10 tag
POOL_TAG_IDS = {"box": 13, "cyl": 14, "prism": 15}


def make_task(shape: str, color: str, rng: np.random.Generator) -> str:
    """Random phrasing of a colour+shape instruction (language diversity)."""
    tmpl = TASK_TEMPLATES[int(rng.integers(len(TASK_TEMPLATES)))]
    return tmpl.format(color=color, shape=shape)


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _sample_box(rng: np.random.Generator) -> tuple[float, float]:
    """Uniform random box centre inside the box region."""
    return (float(rng.uniform(BOX_XY_MIN[0], BOX_XY_MAX[0])),
            float(rng.uniform(BOX_XY_MIN[1], BOX_XY_MAX[1])))


def _clear_of_box(x: float, y: float, bx: float, by: float) -> bool:
    """Spawn point must not overlap the (sampled) drop box footprint."""
    need = BOX_OUTER_HALF + 0.031 + 0.005
    return (abs(x - bx) >= need) or (abs(y - by) >= need)


def _spawn_reachable(x: float, y: float) -> bool:
    """Inside the grid-probed L-shaped reach band (3 heights all OK)."""
    if not (SPAWN_X[0] <= x <= SPAWN_X[1] and SPAWN_Y[0] <= y <= SPAWN_Y[1]):
        return False
    if y > 0.165:
        return False
    if x > 0.215 and y > 0.105:
        return False
    if x > 0.245 and y > 0.055:
        return False
    return True


def _sample_desktop(rng: np.random.Generator,
                    box_xy: tuple[float, float]) -> tuple[float, float, float]:
    """Uniform over the wide L-shaped band, clear of the sampled box."""
    for _ in range(SAMPLE_TRIES):
        x = float(rng.uniform(SPAWN_X[0], SPAWN_X[1]))
        y = float(rng.uniform(SPAWN_Y[0], SPAWN_Y[1]))
        if (_spawn_reachable(x, y)
                and _clear_of_box(x, y, box_xy[0], box_xy[1])):
            return x, y, float(rng.uniform(-math.pi, math.pi))
    # fallback: nominal home (always reachable, box-clear by construction
    # of the box region being south of the pick band)
    return HOME_XY[0], HOME_XY[1], float(rng.uniform(-math.pi, math.pi))


def _sample_place(rng: np.random.Generator,
                  box_xy: tuple[float, float]) -> tuple[float, float]:
    """Drop point: sampled box centre + jitter, inside the opening."""
    j = BOX_PLACE_JITTER
    return (box_xy[0] + float(rng.uniform(-j, j)),
            box_xy[1] + float(rng.uniform(-j, j)))


def _in_box(x: float, y: float, z: float, z_box_rest: float,
            box_xy: tuple[float, float]) -> bool:
    """Object resting inside the (sampled) box (not on the rim / bounced out)."""
    return (abs(x - box_xy[0]) < BOX_GATE_XY
            and abs(y - box_xy[1]) < BOX_GATE_XY
            and z <= z_box_rest + BOX_GATE_Z_ABOVE
            and z >= z_box_rest - 0.01)


class _Sim:
    """Scene + addressing for the dodeca pick (home pose from HOME_TICKS)."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.qadr = np.array([m.joint(n).qposadr[0] for n in ALL])
        self.dadr = np.array([m.joint(n).dofadr[0] for n in ALL])
        # active object rebound by activate(); defaults to POOL[0]
        self.body = m.body(POOL[0]).id
        free = m.joint(f"{POOL[0]}_free").id
        self.obj_qadr = int(m.jnt_qposadr[free])
        self.obj_dadr = int(m.jnt_dofadr[free])
        self.tag_geom = m.geom(f"{POOL[0]}_tag").id
        self.grip_act = m.actuator("gripper_act").id
        grip_jid = m.joint("gripper").id
        self.q_home = np.array([ticks_to_rad(t) for t in HOME_TICKS])
        # Stow home: pan +1.5 rad folds the arm along the -y axis
        # (gripper ~0.06,-0.26, chain stays x<=0.10). Detection sweep over
        # 11 spawns (incl. left-edge cases): pan in [0.9,1.5] = 11/11 hits;
        # negative pans occlude left-edge spawns with the shoulder mesh.
        # Chain x<=0.10 keeps clear of BOTH the pick box (x>=0.115) and the
        # box region (x>=0.15) — nothing blocked at episode start.
        self.q_home[0] = 1.5
        self.q_home[5] = float(np.clip(
            self.q_home[5], m.jnt_range[grip_jid][0], m.jnt_range[grip_jid][1]))
        self.q_home[5] = GRIP_OPEN  # demos start with open jaws
        self.qpos0 = self.data.qpos.copy()
        self.nsub = max(1, round(1.0 / CTRL_HZ / m.opt.timestep))
        self.ids = SimpleNamespace(
            qadr=self.qadr, dadr=self.dadr,
            lo=np.array([m.joint(n).range[0] for n in ALL[:5]]),
            hi=np.array([m.joint(n).range[1] for n in ALL[:5]]),
            tip=m.body("gripper_link").id,
            cube=self.body, cube_qadr=self.obj_qadr, cube_dadr=self.obj_dadr,
        )
        self.attached = False
        self._carry = (np.zeros(3), np.eye(3))
        # ---- object pool: rebinding targets for activate() ----
        self._pool = {}
        for name in POOL:
            jid = m.joint(f"{name}_free").id
            self._pool[name] = dict(
                bid=int(m.body(name).id),
                qadr=int(m.jnt_qposadr[jid]),
                dadr=int(m.jnt_dofadr[jid]),
                tag=int(m.geom(f"{name}_tag").id),
            )
        # default box centre; each episode overwrites via set_box()
        self.box_xy = (0.16, -0.10)
        # constant XY offset: jaw-gap centre minus TCP at a Z_UP grasp
        # (TCP definition sat 29 mm off the pinch line = pad-edge grip)
        self.quat_rests, self.z_rests, self.z_box_rests = {}, {}, {}
        self.activate(POOL[0])
        # bind first body's rests: _measure_jaw_offset reads self.z_rest
        self.quat_rests[POOL[0]], self.z_rests[POOL[0]] = self._derive_rest()
        self.quat_rest = self.quat_rests[POOL[0]]
        self.z_rest = self.z_rests[POOL[0]]
        self.jaw_off = self._measure_jaw_offset()
        # derive per-body rest poses (table + box floor) once
        for name in POOL:
            self.activate(name)
            self.quat_rests[name], self.z_rests[name] = self._derive_rest()
            self.z_box_rests[name] = self._derive_box_rest()
        self.activate(POOL[0])

    def activate(self, name: str,
                 box_half: tuple[float, float, float] | None = None,
                 cyl_r: float | None = None,
                 cyl_h: float | None = None,
                 color: str | None = None) -> None:
        """Make `name` the active object; stash every pool body off-view.

        box_half: (hx, hy, hz) half-extents (cube when equal, brick when
        not). cyl_r/cyl_h: cylinder size. colour: key of COLORS.
        """
        m, d = self.model, self.data
        self.active = name
        for n, info in self._pool.items():
            sx, sy = STASH[n]
            qa = info["qadr"]
            d.qpos[qa:qa + 3] = (sx, sy, 0.05)
            d.qpos[qa + 3:qa + 7] = (1.0, 0.0, 0.0, 0.0)
            d.qvel[info["dadr"]:info["dadr"] + 6] = 0.0
        info = self._pool[name]
        self.body = info["bid"]
        self.obj_qadr = info["qadr"]
        self.obj_dadr = info["dadr"]
        self.tag_geom = info["tag"]
        # per-episode size for the primitive families
        if name == "box":
            hx, hy, hz = box_half if box_half is not None else (0.02, 0.02, 0.02)
            m.geom("box_body").size[:] = (hx, hy, hz)
            m.geom("box_tag").pos[2] = hz + 0.0002
        elif name == "cyl":
            r = float(cyl_r if cyl_r is not None else 0.02)
            hh = float(cyl_h if cyl_h is not None else 0.02)
            sz = m.geom("cyl_body").size
            sz[0], sz[1] = r, hh
            m.geom("cyl_tag").pos[2] = hh + 0.0002
        # colour on the body geom (tag keeps its own texture material)
        if color is not None:
            body_geom = {"box": "box_body", "cyl": "cyl_body",
                         "prism": "prism_body"}[name]
            m.geom(body_geom).rgba[:] = COLORS[color]
        # bind per-body rests only when ALL are derived for this body
        if (name in self.quat_rests and name in self.z_rests
                and name in self.z_box_rests):
            self.quat_rest = self.quat_rests[name]
            self.z_rest = self.z_rests[name]
            self.z_box_rest = self.z_box_rests[name]
        self.attached = False
        mujoco.mj_forward(m, d)

    def _measure_jaw_offset(self) -> np.ndarray:
        """gap-centre(xy) - TCP(xy) at a representative Z_UP grasp pose."""
        from pick_place_demo import Z_UP, multi_seed_ik, tip_pose
        d = self.data
        # nominal grasp over the home spot
        d.qpos[:] = self.qpos0
        d.qpos[self.qadr] = self.q_home
        mujoco.mj_forward(self.model, d)
        cz = self.z_rest
        q, pe, re_ = multi_seed_ik(
            self.model, d, self.ids,
            np.array([HOME_XY[0], HOME_XY[1], cz]),
            self.q_home.copy(), Z_UP, 1.0)
        if pe >= IK_POS_OK or re_ >= IK_ROT_OK:
            raise RuntimeError(f"jaw-offset IK failed pe={pe:.4f} re={re_:.4f}")
        d.qpos[:] = self.qpos0
        d.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, d)
        fixed = jaw = None
        for i in range(self.model.ngeom):
            n = self.model.geom(i).name or ''
            if n == 'finger_fixed_geom':
                fixed = d.geom_xpos[i].copy()
            elif n == 'finger_jaw_geom':
                jaw = d.geom_xpos[i].copy()
        tcp, _ = tip_pose(self.model, d, self.ids, q)
        gap_mid = (fixed + jaw) / 2.0
        return gap_mid[:2] - tcp[:2]

    def set_box(self, bx: float, by: float, yaw: float = 0.0) -> None:
        """Move+spin the static drop box to a sampled centre/yaw."""
        self.box_xy = (float(bx), float(by))
        self.model.body("drop_box").pos[:2] = (self.box_xy[0], self.box_xy[1])
        self.model.body("drop_box").quat[:] = (
            math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        mujoco.mj_forward(self.model, self.data)

    def _derive_box_rest(self) -> float:
        """Settle the dodeca on the box floor once; return its rest z."""
        d = self.data
        d.qpos[:] = self.qpos0
        d.qpos[self.qadr] = self.q_home
        d.qvel[:] = 0.0
        bx, by = self.box_xy
        d.qpos[self.obj_qadr:self.obj_qadr + 3] = (
            bx, by, BOX_FLOOR_TOP + 0.04)
        d.qpos[self.obj_qadr + 3:self.obj_qadr + 7] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_forward(self.model, d)
        for _ in range(900):  # 1.8 s: scale-1.1 dodeca bounces, settle long
            self._hold_arm(self.q_home, GRIP_OPEN)
        z = float(d.xpos[self.body][2])
        # object must actually have landed inside the box
        if not _in_box(d.xpos[self.body][0], d.xpos[self.body][1], z, z,
                       self.box_xy):
            raise RuntimeError(
                f"box rest derive failed: z={z:.4f} "
                f"xy=({d.xpos[self.body][0]:.3f},{d.xpos[self.body][1]:.3f})")
        return z

    def _derive_rest(self) -> tuple[np.ndarray, float]:
        d = self.data
        d.qpos[:] = self.qpos0
        d.qpos[self.qadr] = self.q_home
        d.qvel[:] = 0.0
        d.qpos[self.obj_qadr:self.obj_qadr + 3] = (
            HOME_XY[0], HOME_XY[1], HOME_Z)
        d.qpos[self.obj_qadr + 3:self.obj_qadr + 7] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_forward(self.model, d)
        for _ in range(900):  # 1.8 s: let the identity drop tip flat
            self._hold_arm(self.q_home, GRIP_OPEN)
        quat = d.qpos[self.obj_qadr + 3:self.obj_qadr + 7].copy()
        z = float(d.xpos[self.body][2])
        return quat, z

    # ── state ────────────────────────────────────────────────────────────
    def place(self, x: float, y: float, yaw: float) -> tuple[float, float, float]:
        """Reset arm to home, set the dodeca at the sample (no slide), settle."""
        m, d = self.model, self.data
        m.body_gravcomp[self.body] = 0.0
        self.attached = False
        d.qpos[:] = self.qpos0
        d.qpos[self.qadr] = self.q_home
        d.qvel[:] = 0.0
        d.qpos[self.obj_qadr:self.obj_qadr + 3] = (x, y, self.z_rest)
        d.qpos[self.obj_qadr + 3:self.obj_qadr + 7] = _qmul(
            np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]),
            self.quat_rest)
        mujoco.mj_forward(m, d)
        for _ in range(SETTLE_TICKS):  # arm held kinematically (gear=0 actuators)
            self._hold_arm(self.q_home, GRIP_OPEN)
        return tuple(float(v) for v in d.xpos[self.body])  # type: ignore[return-value]

    def _hold_arm(self, q_arm: np.ndarray, grip: float) -> None:
        d = self.data
        for _ in range(self.nsub):
            d.qpos[self.qadr[:5]] = q_arm[:5]
            # zero ALL qvel each substep — including the gripper dof.
            # Arm-only zeroing lets the gripper servo chatter (qvel +-8,
            # position frozen at q~0.69) and the jaw never closes.
            d.qvel[:] = 0.0
            d.ctrl[self.grip_act] = grip
            mujoco.mj_step(self.model, d)

    # ── planning (IK mutates qpos; caller re-places before execution) ────
    def plan(self, cx: float, cy: float, cz: float,
             px: float, py: float) -> list[np.ndarray] | str:
        """pre -> grasp -> lift -> over_box -> into_box joint configs."""
        warm = self.q_home.copy()
        qs: list[np.ndarray] = []
        lift_z = cz + LIFT_WAYPOINT_ABOVE
        # aim the JAW GAP centre at the target, not the TCP definition
        # point: TCP = gap_centre - jaw_off  ->  gap_centre lands on target
        ox, oy = self.jaw_off
        waypoints = [
            ((cx - ox, cy - oy, GRASP_PRE_Z), "pre"),
            ((cx - ox, cy - oy, cz), "grasp"),
            ((cx - ox, cy - oy, lift_z), "lift"),
            # horizontal transit at lift height (clears the 4.5 cm rim)
            ((px - ox, py - oy, lift_z), "carry"),
            # drop: jaw gap centred on the box, object released onto floor
            ((px - ox, py - oy, self.z_box_rest), "place_down"),
        ]
        for pos, kind in waypoints:
            q, pe, re = solve_ik(self.model, self.data, self.ids,
                                 np.array(pos), warm, Z_UP, 1.0)
            if pe >= IK_POS_OK or re >= IK_ROT_OK:
                q, pe, re = multi_seed_ik(self.model, self.data, self.ids,
                                          np.array(pos), warm, Z_UP, 1.0)
            if kind == "lift":
                # lift only needs enough height (spec: >= 5 cm), not 5 mm XY
                tcp, _ = tip_pose(self.model, self.data, self.ids, q)
                if tcp[2] < cz + 0.05:
                    return f"lift tcp_z={tcp[2]:.3f} < {cz + 0.05:.3f}"
            elif kind == "carry":
                # horizontal transit: XY tolerance relaxed to 2 cm (the
                # place_down waypoint re-solves the same xy precisely;
                # strict 1 cm here made wide-box samples uncarryable)
                if pe >= 0.02 or re >= IK_ROT_OK:
                    return f"IK {kind} {pos} pe={pe:.4f} re={re:.4f}"
            elif pe >= IK_POS_OK or re >= IK_ROT_OK:
                return f"IK {kind} {pos} pe={pe:.4f} re={re:.4f}"
            qs.append(q)
            warm = q
        return qs

    # ── gates + carry (pick_place_demo attach convention) ────────────────
    def in_gripper(self) -> bool:
        """Object centred in the jaw GAP (TCP + jaw_off), not at raw TCP."""
        ee, _rot = live_tcp(self.data, self.ids)
        gap = ee[:2] + self.jaw_off
        obj = self.data.qpos[self.obj_qadr:self.obj_qadr + 3]
        rel_xy = obj[:2] - gap
        rel_z = obj[2] - ee[2]
        return bool(np.linalg.norm(rel_xy) < 0.025 and abs(rel_z) < 0.045)

    def _in_tip_subtree(self, bid: int) -> bool:
        while bid > 0:
            if bid == self.ids.tip:
                return True
            bid = int(self.model.body_parentid[bid])
        return False

    def jaws_touch(self) -> bool:
        """True when the MOVING jaw presses on the dodeca.

        Only the moving jaw counts: the fixed finger already rests against
        the object at the descend pose (verified), so a generic gripper
        contact would fire before any closing happens.
        """
        d, m = self.data, self.model
        jaw = int(m.body('moving_jaw_so101_v1_link').id)
        for i in range(d.ncon):
            c = d.contact[i]
            b1 = int(m.geom_bodyid[c.geom1])
            b2 = int(m.geom_bodyid[c.geom2])
            if (b1 == self.body and b2 == jaw) or (b2 == self.body and b1 == jaw):
                return True
        return False

    def attach(self) -> None:
        d = self.data
        # 穿模 fix: push the object out of any finger penetration BEFORE
        # capturing the carry offset, so the weld never freezes a clip
        self._resolve_finger_penetration()
        ee, ee_rot = live_tcp(d, self.ids)
        obj_rot = np.zeros(9)
        mujoco.mju_quat2Mat(obj_rot, d.qpos[self.obj_qadr + 3:self.obj_qadr + 7])
        offset = ee_rot.T @ (d.qpos[self.obj_qadr:self.obj_qadr + 3] - ee)
        rotmat = ee_rot.T @ obj_rot.reshape(3, 3)
        self._carry = (offset, rotmat)
        self.model.body_gravcomp[self.body] = 1.0
        self.attached = True

    def _resolve_finger_penetration(self) -> None:
        """Translate the dodeca out of finger contacts (dist < 0)."""
        d, m = self.data, self.model
        jaw_bid = int(m.body('moving_jaw_so101_v1_link').id)
        tip_chain = {self.ids.tip, jaw_bid}
        for _ in range(4):  # a few passes settle multi-contact cases
            moved = False
            for i in range(d.ncon):
                c = d.contact[i]
                b1 = int(m.geom_bodyid[c.geom1])
                b2 = int(m.geom_bodyid[c.geom2])
                on_obj_1 = b1 == self.body
                on_finger = b2 in tip_chain
                on_obj_2 = b2 == self.body
                on_finger_1 = b1 in tip_chain
                if not ((on_obj_1 and on_finger) or (on_obj_2 and on_finger_1)):
                    continue
                dist = float(c.dist)
                if dist >= 0:
                    continue
                n = np.array(c.frame[:3], dtype=float)  # contact normal (geom1->geom2)
                push = (-dist + 1e-5) * n
                # if the OBJECT is geom1, normal points object->finger:
                # move object along -n; if object is geom2: along +n
                if on_obj_1:
                    push = -push
                d.qpos[self.obj_qadr:self.obj_qadr + 3] += push
                moved = True
            mujoco.mj_forward(m, d)
            if not moved:
                break

    def detach(self) -> None:
        """Release the weld: gravity takes over at the current pose."""
        self.model.body_gravcomp[self.body] = 0.0
        self.attached = False
        mujoco.mj_forward(self.model, self.data)

    def carry(self) -> None:
        """Teleport the attached dodeca onto the live TCP frame."""
        if not self.attached:
            return
        d = self.data
        offset, rotmat = self._carry
        ee, ee_rot = live_tcp(d, self.ids)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (ee_rot @ rotmat).reshape(-1))
        d.qpos[self.obj_qadr:self.obj_qadr + 3] = ee + ee_rot @ offset
        d.qpos[self.obj_qadr + 3:self.obj_qadr + 7] = quat
        d.qvel[self.obj_dadr:self.obj_dadr + 6] = 0.0
        mujoco.mj_forward(self.model, d)

    def finite(self) -> bool:
        return bool(np.isfinite(self.data.qpos).all()
                    and np.isfinite(self.data.xpos[self.body]).all())


def _seg_ticks(q0: np.ndarray, q1: np.ndarray) -> int:
    return max(2, int(math.ceil(float(np.max(np.abs(q1 - q0))) / SEG_STEP)))


class _Recorder:
    """Renders both cameras and feeds frames + GT to the dataset writer."""

    def __init__(self, sim: _Sim, dataset: LeRobotDataset,
                 gt_log: list | None = None) -> None:
        self.sim = sim
        self.dataset = dataset
        self.gt_log = gt_log
        self.task = TASK
        self.gt_local: list[np.ndarray] = []
        self.renderer = mujoco.Renderer(sim.model, height=CAM_H, width=CAM_W)
        self.tick = 0
        self.frames = 0

    def control_tick(self, q_cmd: np.ndarray, grip: float) -> None:
        """One 50 Hz tick: kinematic arm hold + physics + record at 25 Hz."""
        self.sim._hold_arm(q_cmd, grip)
        if self.sim.attached:
            self.sim.carry()
            mujoco.mj_forward(self.sim.model, self.sim.data)
        self.tick += 1
        # 50 Hz control AND record (2026-11-27: user asked for higher fps)
        self._record(q_cmd, grip)

    def _record(self, q_cmd: np.ndarray, grip: float) -> None:
        sim, d = self.sim, self.sim.data
        # 10D pose = TOP TAG pose + pixel anchor (2026-11-26 TagVLA-full):
        # [x,y,z, qw,qx,qy,qz, visible, u,v]; train GT and eval PnP same
        # quantity; u,v = tag projected into the POLICY frame (640x480).
        tpos = d.geom_xpos[sim.tag_geom].copy()
        tmat = d.geom_xmat[sim.tag_geom].reshape(3, 3)
        tquat = np.zeros(4)
        mujoco.mju_mat2Quat(tquat, tmat.reshape(-1))  # wxyz
        # overhead_cam at (0,0,0.45) identity: optical axis = -z world
        z_cam = max(0.45 - float(tpos[2]), 1e-3)
        u = (POLICY_FX * float(tpos[0]) / z_cam + POLICY_CX) / POLICY_W
        v = (POLICY_FY * float(tpos[1]) / z_cam + POLICY_CY) / POLICY_H
        state = d.qpos[sim.qadr].astype(np.float32)
        action = q_cmd.astype(np.float32)
        action[5] = grip
        self.renderer.update_scene(d, camera="overhead_cam")
        top = self.renderer.render()
        self.renderer.update_scene(d, camera="wrist_cam")
        wrist = self.renderer.render()
        pose = np.array([tpos[0], tpos[1], tpos[2],
                         tquat[0], tquat[1], tquat[2], tquat[3], 1.0,
                         float(np.clip(u, 0.0, 1.0)),
                         float(np.clip(v, 0.0, 1.0))],
                        dtype=np.float32)
        self.dataset.add_frame({
            "task": self.task,
            "observation.images.top": top,
            "observation.images.wrist": wrist,
            "observation.state": state,
            "action": action,
            "observation.pose": pose,
        })
        self.gt_local.append(tpos)  # legacy GT log: tag position
        self.frames += 1

    def commit(self) -> None:
        """save_episode + extend the shared GT log with this episode's frames."""
        if self.frames:
            self.dataset.save_episode(parallel_encoding=False)
            if self.gt_log is not None:
                self.gt_log.extend(self.gt_local)
        self.gt_local = []
        self.frames = 0
        self.tick = 0

    def abort(self) -> None:
        self.dataset.clear_episode_buffer()
        self.gt_local = []
        self.frames = 0
        self.tick = 0


def _run_episode(sim: _Sim, rec: _Recorder, rng: np.random.Generator) -> str | None:
    """One pick-and-place attempt. None on success (committed), else reason."""
    # random shape + size + colour + phrasing (2026-11-26 generalisation)
    name = POOL[int(rng.integers(len(POOL)))]
    color = COLOR_NAMES[int(rng.integers(len(COLOR_NAMES)))]
    if name == "box":
        lo, hi = BOX_HALF_RANGE
        # cube: equal half-extents; brick: stretched one axis (aspect ~1.6)
        if rng.random() < 0.5:
            h = float(rng.uniform(lo, hi))
            halves = (h, h, h)
        else:
            # brick: one long axis (>= 1.4 * lo so hy's range stays valid)
            hx = float(rng.uniform(1.4 * lo, hi))
            hy = float(rng.uniform(lo, hx / 1.4))
            hz = float(rng.uniform(lo, hi))
            halves = (hx, hy, hz)
        shape_word = "cube" if abs(halves[0] - halves[1]) < 0.004 else "block"
        sim.activate(name, box_half=halves, color=color)
    elif name == "cyl":
        sim.activate(name,
                     cyl_r=float(rng.uniform(*CYL_R_RANGE)),
                     cyl_h=float(rng.uniform(*CYL_H_RANGE)),
                     color=color)
        shape_word = SHAPE_WORD[name]
    else:
        sim.activate(name, color=color)
        shape_word = SHAPE_WORD[name]
    rec.task = make_task(shape_word, color, rng)
    box_xy = _sample_box(rng)
    box_yaw = float(rng.uniform(-math.pi, math.pi))  # random box orientation
    sim.set_box(*box_xy, yaw=box_yaw)
    x, y, yaw = _sample_desktop(rng, box_xy)
    cx, cy, cz = sim.place(x, y, yaw)
    px, py = _sample_place(rng, box_xy)
    plan = sim.plan(cx, cy, cz, px, py)
    if isinstance(plan, str):
        return plan
    # restore the settled state (plan's IK mutated qpos); deterministic settle
    cx, cy, cz = sim.place(x, y, yaw)

    q_from = sim.q_home.copy()

    def walk(target: np.ndarray, grip: float) -> bool:
        nonlocal q_from
        n = _seg_ticks(q_from, target)
        for k in range(n):
            q = q_from + (target - q_from) * (k + 1) / n
            rec.control_tick(q, grip)
            if not sim.finite():
                return False
        q_from = target.copy()
        return True

    # home -> pre -> descend (open jaws, joint-space interpolation)
    if not walk(plan[0], GRIP_OPEN):
        return "nan during approach"
    if not walk(plan[1], GRIP_OPEN):
        return "nan during descend"

    # close: command GRIP_CLOSE, jaws visibly travel shut; the MOVING jaw's
    # FIRST contact while the object is still inside the jaw span welds it
    # (2026-11-25 ruling: 闭合才能夹到). If the object squirts out sideways
    # before contact (yaw-dependent squeeze, ~1/4 of wide-box samples),
    # abort fast instead of burning the full close budget.
    closed = False
    eject_rel = 0.03          # object leaves the jaw GAP centre -> eject
    for k in range(CLOSE_MAX_TICKS):
        rec.control_tick(q_from, GRIP_CLOSE)
        if not sim.finite():
            return "nan during close"
        ee, _ = live_tcp(sim.data, sim.ids)
        # design position: object sits at the jaw GAP centre = TCP + jaw_off
        gap = ee[:2] + sim.jaw_off
        obj = sim.data.xpos[sim.body]
        rel_gap = obj[:2] - gap
        rel_z = obj[2] - ee[2]
        if np.linalg.norm(rel_gap) > eject_rel:
            return f"ejected rel={np.round(rel_gap, 3).tolist()}"
        # tight weld: attach offset IS the future place error — only grab
        # while the object is centred in the gap (<= 2 cm)
        if k > 10 and sim.jaws_touch() and np.linalg.norm(rel_gap) < 0.02 \
                and abs(rel_z) < 0.045:
            closed = True
            break
    if not closed:
        ee, _ = live_tcp(sim.data, sim.ids)
        gap = ee[:2] + sim.jaw_off
        rel_gap = sim.data.xpos[sim.body][:2] - gap
        return (f"close no-clamp touch={sim.jaws_touch()} "
                f"rel={np.round(rel_gap, 3).tolist()}")
    sim.attach()
    # freeze the jaw at its contact position: commanding GRIP_CLOSE here
    # keeps pressing -> visible 穿模 into the object during the hold/carry
    hold_grip = float(sim.data.qpos[sim.qadr[5]])

    # brief hold at the clamp (welded, no extra squeeze)
    for _ in range(CLOSE_HOLD_TICKS):
        rec.control_tick(q_from, hold_grip)
        if not sim.finite():
            return "nan during hold"

    # lift >= 5 cm carrying the object
    if not walk(plan[2], hold_grip):
        return "nan during lift"
    obj_z = float(sim.data.xpos[sim.body][2])
    if obj_z < cz + 0.05:
        return f"lift {obj_z - cz:.3f} < 0.05"

    # carry horizontally to above the place target, then lower
    if not walk(plan[3], hold_grip):
        return "nan during carry"
    if not walk(plan[4], hold_grip):
        return "nan during place_down"

    # release: ramp open; weld drops on the FIRST open tick
    released = False
    for k in range(OPEN_RAMP_TICKS):
        grip = hold_grip + (GRIP_OPEN - hold_grip) * min(
            1.0, (k + 1) / OPEN_RAMP_TICKS)
        if not released:
            sim.detach()
            released = True
        rec.control_tick(q_from, grip)
        if not sim.finite():
            return "nan during open"

    # retreat home FIRST so the opening jaws cannot catch the object and
    # perch it on a finger (observed: settle-at-place left z=0.083)
    if not walk(sim.q_home, GRIP_OPEN):
        return "nan during retreat"

    # settle clear of the arm, then gate the release
    for _ in range(SETTLE_TICKS):
        rec.control_tick(sim.q_home, GRIP_OPEN)
        if not sim.finite():
            return "nan during settle"

    # in-box gate: object actually resting inside the drop box?
    obj = sim.data.xpos[sim.body]
    if not _in_box(float(obj[0]), float(obj[1]), float(obj[2]),
                   sim.z_box_rest, sim.box_xy):
        miss = math.hypot(obj[0] - sim.box_xy[0], obj[1] - sim.box_xy[1])
        return (f"not-in-box miss={miss:.3f} z={obj[2]:.3f} "
                f"z_box_rest={sim.z_box_rest:.3f}")

    rec.commit()
    return None


def collect(out_dir: str | Path, episodes: int = 300, seed: int = 0,
            gt_log: list | None = None, max_tries: int = MAX_TRIES,
            resume: bool = False) -> dict:
    """Write `episodes` successful picks into a LeRobot dataset.

    resume=True appends to an existing finalized dataset (batch-safe
    collection: run 200 x N with resume; a crash loses only the current
    batch, earlier batches stay readable).
    """
    root = Path(out_dir)
    repo_id = f"local/{root.name}"
    features = {
        "observation.images.top": {
            "dtype": "video", "shape": (CAM_H, CAM_W, 3),
            "names": ["height", "width", "channels"]},
        "observation.images.wrist": {
            "dtype": "video", "shape": (CAM_H, CAM_W, 3),
            "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (6,),
                              "names": JOINT_NAMES},
        "action": {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES},
        "observation.pose": {"dtype": "float32", "shape": (10,),
                             "names": ["x", "y", "z", "qw", "qx", "qy", "qz",
                                       "visible", "u", "v"]},
    }
    if resume:
        if not root.exists():
            raise FileNotFoundError(f"--resume: dataset not found at {root}")
        dataset = LeRobotDataset.resume(
            repo_id, root=root, rgb_encoder=FAST_RGB,
            streaming_encoding=True, encoder_threads=2,
        )
        print(f"resuming {root} "
              f"(existing episodes={dataset.meta.total_episodes})", flush=True)
    else:
        if root.exists():
            raise FileExistsError(
                f"refusing to write into existing {root} (use --resume)")
        root.parent.mkdir(parents=True, exist_ok=True)
        dataset = LeRobotDataset.create(
            repo_id=repo_id, fps=RECORD_FPS, features=features, root=root,
            robot_type="so101", rgb_encoder=FAST_RGB,
            streaming_encoding=True, encoder_threads=2,
        )

    sim = _Sim()
    rec = _Recorder(sim, dataset, gt_log)
    rng = np.random.default_rng(seed)
    aborts = 0
    t0 = time.time()
    try:
        for ep in range(episodes):
            reason = None
            for _try in range(max_tries):
                reason = _run_episode(sim, rec, rng)
                if reason is None:
                    break
                rec.abort()  # drop any frames the failed attempt recorded
                aborts += 1
                print(f"[ep {ep + 1}/{episodes}] abort ({reason}), "
                      f"re-sample [{aborts} aborts]", flush=True)
            if reason is not None:
                raise RuntimeError(
                    f"episode {ep + 1} failed {max_tries} tries: {reason}")
            if (ep + 1) % 10 == 0 or episodes <= 5:
                elapsed = time.time() - t0
                print(f"[ep {ep + 1}/{episodes}] saved "
                      f"(total aborts={aborts} elapsed={elapsed:.0f}s)",
                      flush=True)
    finally:
        dataset.finalize()

    elapsed = time.time() - t0
    return {
        "episodes": episodes,
        "aborts": aborts,
        "abort_rate": aborts / max(1, episodes + aborts),
        "frames": int(dataset.meta.total_frames),
        "repo_id": repo_id,
        "seconds": elapsed,
        "path": str(root),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--episodes", type=int, default=300,
                    help="successful episodes to write (default 300)")
    ap.add_argument("--out", default=None,
                    help="dataset dir (default data/dodeca_pick_sim_<ts>)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="append to an existing finalized dataset at --out")
    args = ap.parse_args()

    out = (Path(args.out) if args.out
           else DATA_ROOT / f"dodeca_pick_sim_{datetime.now():%Y%m%d_%H%M%S}")
    stats = collect(out, episodes=args.episodes, seed=args.seed,
                    resume=args.resume)
    print(f"done: {stats['episodes']} episodes, {stats['aborts']} aborts "
          f"(rate {stats['abort_rate']:.1%}), {stats['frames']} frames, "
          f"{stats['seconds']:.0f}s -> {stats['path']}")


if __name__ == "__main__":
    main()
