"""Scripted pick demonstrations for the tagged dodecahedron -> LeRobot dataset.

Spec §4.3: open-loop joint-space interpolation home -> above (pre-grasp) ->
descend -> close gripper -> lift >= 5 cm, written as a LeRobot dataset with a
clean ``observation.pose`` column (spec §5: no noise on write; noise/drop
augmentation happens on the training-read side in Task 5).

Per frame (25 Hz, mirroring record_web_so101.py):
  observation.state   6 joint positions rad (actual qpos)
  action              6 joint commands rad (what the interpolator commanded)
  observation.images.top / .wrist   640x480 RGB
  observation.pose    [x, y, z, visible] float32, visible always 1

Grasp convention: after the close segment an honest in-gripper gate inspects
MuJoCo actual state (the pick_place_demo attach gate); on success the object
is carried by kinematic attach — every-embodied convention used across this
repo; physics-grasp squeeze is explicitly stage-2 in dodeca_scene.xml and
measured 0/12 lifts in a probe (2026-11-24). Gate failure / IK failure / NaN
aborts the episode: the buffer is cleared and the desktop pose re-sampled
(xy ±5 cm around home, yaw uniform — spec §4.5), with the abort counted.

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
TASK = "pick up the dodecahedron"
RECORD_FPS = 25
CTRL_HZ = 50.0
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex",
               "wrist_flex", "wrist_roll", "gripper"]

# desk home of the dodeca in dodeca_scene.xml; ±5 cm box + yaw (spec §4.5)
HOME_XY = (0.18, 0.06)
HOME_Z = 0.03
POSE_HALF = 0.05
GRASP_PRE_Z = 0.07          # pre-grasp TCP height (reachable across the box)
LIFT_TCP_ABOVE_REST = 0.06  # >= 5 cm object lift with the attach offset ~0
CLOSE_RAMP_TICKS = 30       # gripper open->close ramp at 50 Hz
CLOSE_HOLD_TICKS = 20       # squeeze hold before the gate
SEG_STEP = 0.03             # rad per 50 Hz tick (1.5 rad/s cap per joint)
SETTLE_TICKS = 150          # 0.3 s object settle after placement
MAX_TRIES = 10              # abort+re-sample attempts per episode slot

# Rejection clearance vs other desk objects (dodeca circumradius ~0.031 m).
# red_cube AABB half-extent; banana = capsule core along y at x=0.24.
CUBE_XY, CUBE_HALF = (0.24, 0.0), 0.022
CUBE_CLEAR = 0.036          # 0.031 + 0.0022 half + margin
BANANA_XY, BANANA_R, BANANA_HALF_LEN = (0.24, 0.13), 0.016, 0.045
BANANA_CLEAR = 0.052        # 0.031 + 0.016 + margin
# apple (0.20,-0.14) and cup (0.27,-0.06) are provably clear of the ±5 cm
# box (nearest box corner stays > 7 cm away) — not sampled against.
SAMPLE_TRIES = 50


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


def _clear_of_desk_objects(x: float, y: float) -> bool:
    dx = max(CUBE_XY[0] - CUBE_HALF - x, x - (CUBE_XY[0] + CUBE_HALF), 0.0)
    dy = max(CUBE_XY[1] - CUBE_HALF - y, y - (CUBE_XY[1] + CUBE_HALF), 0.0)
    if math.hypot(dx, dy) < CUBE_CLEAR:
        return False
    by = min(max(y, BANANA_XY[1] - BANANA_HALF_LEN),
             BANANA_XY[1] + BANANA_HALF_LEN)
    if math.hypot(x - BANANA_XY[0], y - by) < BANANA_CLEAR:
        return False
    return True


def _sample_desktop(rng: np.random.Generator) -> tuple[float, float, float]:
    """xy uniform in ±5 cm (rejected when inside a desk object), yaw uniform."""
    for _ in range(SAMPLE_TRIES):
        x = HOME_XY[0] + rng.uniform(-POSE_HALF, POSE_HALF)
        y = HOME_XY[1] + rng.uniform(-POSE_HALF, POSE_HALF)
        if _clear_of_desk_objects(x, y):
            return x, y, float(rng.uniform(-math.pi, math.pi))
    return HOME_XY[0], HOME_XY[1], float(rng.uniform(-math.pi, math.pi))


class _Sim:
    """Scene + addressing for the dodeca pick (home pose from HOME_TICKS)."""

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.body = m.body("dodeca").id
        self.qadr = np.array([m.joint(n).qposadr[0] for n in ALL])
        self.dadr = np.array([m.joint(n).dofadr[0] for n in ALL])
        free = m.joint("dodeca_free").id
        self.obj_qadr = int(m.jnt_qposadr[free])
        self.obj_dadr = int(m.jnt_dofadr[free])
        self.grip_act = m.actuator("gripper_act").id
        grip_jid = m.joint("gripper").id
        self.q_home = np.array([ticks_to_rad(t) for t in HOME_TICKS])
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
        # Mesh identity is ~32 deg off face-flat: dropping at identity slides
        # the dodeca 15 mm during settle (measured), pushing samples outside
        # the ±5 cm box. Settle once here, then place future episodes
        # directly at the stable face-down pose (z = inradius, quat below).
        self.quat_rest, self.z_rest = self._derive_rest()

    def _derive_rest(self) -> tuple[np.ndarray, float]:
        d = self.data
        d.qpos[:] = self.qpos0
        d.qpos[self.qadr] = self.q_home
        d.qvel[:] = 0.0
        d.qpos[self.obj_qadr:self.obj_qadr + 3] = (
            HOME_XY[0], HOME_XY[1], HOME_Z)
        d.qpos[self.obj_qadr + 3:self.obj_qadr + 7] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_forward(self.model, d)
        for _ in range(300):  # 0.6 s: let the identity drop tip flat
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
            d.qvel[self.dadr[:5]] = 0.0
            d.ctrl[self.grip_act] = grip
            mujoco.mj_step(self.model, d)

    # ── planning (IK mutates qpos; caller re-places before execution) ────
    def plan(self, cx: float, cy: float, cz: float) -> list[np.ndarray] | str:
        """pre -> grasp -> lift joint configs; warm-chained from home."""
        warm = self.q_home.copy()
        qs: list[np.ndarray] = []
        waypoints = [
            ((cx, cy, GRASP_PRE_Z), "pre"),
            ((cx, cy, cz), "grasp"),
            ((cx, cy, cz + LIFT_TCP_ABOVE_REST), "lift"),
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
            elif pe >= IK_POS_OK or re >= IK_ROT_OK:
                return f"IK {kind} {pos} pe={pe:.4f} re={re:.4f}"
            qs.append(q)
            warm = q
        return qs

    # ── gates + carry (pick_place_demo attach convention) ────────────────
    def in_gripper(self) -> bool:
        ee, rot = live_tcp(self.data, self.ids)
        rel = rot.T @ (self.data.qpos[self.obj_qadr:self.obj_qadr + 3] - ee)
        return bool(np.linalg.norm(rel[:2]) < 0.025 and abs(rel[2]) < 0.045)

    def attach(self) -> None:
        d = self.data
        ee, ee_rot = live_tcp(d, self.ids)
        obj_rot = np.zeros(9)
        mujoco.mju_quat2Mat(obj_rot, d.qpos[self.obj_qadr + 3:self.obj_qadr + 7])
        offset = ee_rot.T @ (d.qpos[self.obj_qadr:self.obj_qadr + 3] - ee)
        rotmat = ee_rot.T @ obj_rot.reshape(3, 3)
        self._carry = (offset, rotmat)
        self.model.body_gravcomp[self.body] = 1.0
        self.attached = True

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
        if self.tick % 2 == 0:  # 50 Hz control -> 25 Hz record
            self._record(q_cmd, grip)

    def _record(self, q_cmd: np.ndarray, grip: float) -> None:
        sim, d = self.sim, self.sim.data
        pose64 = d.xpos[sim.body].copy()  # clean GT (spec §5: no noise)
        state = d.qpos[sim.qadr].astype(np.float32)
        action = q_cmd.astype(np.float32)
        action[5] = grip
        self.renderer.update_scene(d, camera="overhead_cam")
        top = self.renderer.render()
        self.renderer.update_scene(d, camera="wrist_cam")
        wrist = self.renderer.render()
        pose = np.array([pose64[0], pose64[1], pose64[2], 1.0], dtype=np.float32)
        self.dataset.add_frame({
            "task": TASK,
            "observation.images.top": top,
            "observation.images.wrist": wrist,
            "observation.state": state,
            "action": action,
            "observation.pose": pose,
        })
        self.gt_local.append(pose64)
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
    """One attempt. Returns None on success (episode committed), else reason."""
    x, y, yaw = _sample_desktop(rng)
    cx, cy, cz = sim.place(x, y, yaw)
    plan = sim.plan(cx, cy, cz)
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

    # close: hold arm at grasp, ramp gripper open -> closed + squeeze hold
    for k in range(CLOSE_RAMP_TICKS + CLOSE_HOLD_TICKS):
        grip = GRIP_OPEN + (GRIP_CLOSE - GRIP_OPEN) * min(
            1.0, (k + 1) / CLOSE_RAMP_TICKS)
        rec.control_tick(q_from, grip)
        if not sim.finite():
            return "nan during close"

    # honest MuJoCo gate: object actually between the jaws?
    if not sim.in_gripper():
        ee, _ = live_tcp(sim.data, sim.ids)
        rel = sim.data.xpos[sim.body] - ee
        return f"not grasped rel={np.round(rel, 3).tolist()}"
    sim.attach()

    # lift >= 5 cm with the attached object (carry each tick)
    if not walk(plan[2], GRIP_CLOSE):
        return "nan during lift"

    obj_z = float(sim.data.xpos[sim.body][2])
    if obj_z < cz + 0.05:
        return f"lift {obj_z - cz:.3f} < 0.05"

    rec.commit()
    return None


def collect(out_dir: str | Path, episodes: int = 300, seed: int = 0,
            gt_log: list | None = None, max_tries: int = MAX_TRIES) -> dict:
    """Write `episodes` successful picks into a fresh LeRobot dataset."""
    root = Path(out_dir)
    if root.exists():
        raise FileExistsError(f"refusing to write into existing {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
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
        "observation.pose": {"dtype": "float32", "shape": (4,),
                             "names": ["x", "y", "z", "visible"]},
    }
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
    args = ap.parse_args()

    out = (Path(args.out) if args.out
           else DATA_ROOT / f"dodeca_pick_sim_{datetime.now():%Y%m%d_%H%M%S}")
    stats = collect(out, episodes=args.episodes, seed=args.seed)
    print(f"done: {stats['episodes']} episodes, {stats['aborts']} aborts "
          f"(rate {stats['abort_rate']:.1%}), {stats['frames']} frames, "
          f"{stats['seconds']:.0f}s -> {stats['path']}")


if __name__ == "__main__":
    main()
