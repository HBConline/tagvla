"""Closed-loop dodeca eval: baseline vs pose SmolVLA (spec §4.5).

Reuses the sim_smolvla_so101 actuation skeleton (goal-tick slewing, kinematic
arm hold, gripper through its position actuator) on the Task-1 dodeca scene,
with the Task-4 `_Sim` placement/attach machinery for honest grasp gating.

Per policy step (25 Hz):
  policy frames  overhead+wrist RGB 640x480  -> build_batch (both modes)
  side path      render_side 1600x1200 -> tag_pose_from_rgb(id) -> 8D tag pose
                 pose run: batch["observation.pose"] = 4-vector (visible=0
                 zeros on a drop — the model's no-detection convention)
                 baseline: key omitted entirely, detector not run
  action         runner.select_action(batch) -> 6 joint targets (rad)

Success (spec §4.5⚙): grasped (honest in_gripper gate -> kinematic attach,
the repo's every-embodied convention — physics-grasp is stage-2 in
dodeca_scene.xml) -> resting inside the drop box -> held 2 s (50 policy
steps at EVAL_HZ). Initial pose: xy ±5 cm around home, yaw random, paired
seeds across modes (seed = seed_base + trial).

Gate (spec 反目标3 / Review Focus 3): main() refuses to start when
outputs/pose_gate.json is missing or pass=false — run scripts/pose_gate.py
first. run_eval() itself does not re-check (tests drive it directly).

Usage:
  python scripts/eval_dodeca_sim.py --trials 50 --pose --ckpt <pose_ckpt>
  python scripts/eval_dodeca_sim.py --trials 50 --no-pose --ckpt <base_ckpt>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

# allow `import apriltag_pose` / `collect_dodeca_demos` whether run as script
# or loaded from tests (same pattern as pose_gate.py)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from apriltag_pose import (  # noqa: E402
    POOL_TAG_S_M,
    camera_K,
    render_side,
    tag_pose_from_rgb,
)
from collect_dodeca_demos import (  # noqa: E402
    BOX_HALF_RANGE, COLOR_NAMES, CYL_H_RANGE, CYL_R_RANGE, POLICY_CX,
    POLICY_CY, POLICY_FX, POLICY_FY, POLICY_H, POLICY_W, POOL,
    POOL_TAG_IDS, TASK, _Sim, _in_box, _sample_box, _sample_desktop, make_task,
)
from eval_smolvla_so101 import (  # noqa: E402
    CAM_H,
    CAM_W,
    EVAL_HZ,
    MAX_STEP_TICKS,
    build_batch,
    load_policy,
    predict,
    rad_to_ticks,
    ticks_to_rad,
)

ROOT = Path(__file__).resolve().parents[1]
GATE_JSON = ROOT / "outputs" / "pose_gate.json"
FACES = ROOT / "assets" / "so101_mesh" / "dodeca_scene_faces.npz"
OUT_ROOT = ROOT / "outputs" / "eval_dodeca"

SIDE_W, SIDE_H = 1600, 1200          # side-path detection render (§4.5a)
HOLD_S = 2.0                          # success: resting INSIDE the box for 2 s
HOLD_STEPS = max(1, int(round(HOLD_S * EVAL_HZ)))  # 50 policy steps @25 Hz
SERVO_SUBSTEPS = 1                    # 50 Hz servo tick per 50 Hz policy step
GRIP_ATTACH_MAX = 0.8                 # rad: jaws mostly closed before attach
GRIP_RELEASE_MIN = 1.0                # rad: jaws opened past this = release
                                       # (collect detaches on the first open
                                       # tick; eval must too — otherwise the
                                       # weld drags the object back out on
                                       # retreat and the in-box hold can
                                       # never accumulate HOLD_STEPS)
APPROACH_M = 0.10                     # segment metric: TCP within 10 cm of obj
STAGES = ("start", "approach", "grasp", "lift", "place")
# --- robustness profile (pose ablation x sensory degradation) ---
BOX_TAG_ID = 12                 # drop-box inner-floor tag: wrong-pose feed
BOX_TAG_S_M = 0.08              # box tag full side (BOX_TAG_HALF*2), PnP scale
HARD_BRIGHT = 0.55              # domain "hard": brightness scale
HARD_CONTRAST = 0.75            # domain "hard": contrast about mid-grey
HARD_SIGMA = 15.0               # domain "hard": additive Gaussian sigma (8-bit)


def _perturb(img: np.ndarray, nrng: np.random.Generator) -> np.ndarray:
    """Sensory degradation: contrast -> brightness -> additive Gaussian noise.

    Applied to EVERY camera frame (policy top/wrist AND the side detection
    render) so the tag pipeline degrades honestly under domain shift.
    Deterministic per trial via nrng (seeded from the paired trial seed).
    """
    x = img.astype(np.float32)
    x = (x - 127.5) * HARD_CONTRAST + 127.5
    x *= HARD_BRIGHT
    x += nrng.normal(0.0, HARD_SIGMA, x.shape).astype(np.float32)
    return np.clip(x, 0, 255).astype(np.uint8)


def check_gate(gate_path: Path = GATE_JSON) -> dict | None:
    """Load the Task-2 precision gate; None (with stderr msg) = refuse to run."""
    if not gate_path.is_file():
        print(
            f"ERROR: {gate_path} missing — run scripts/pose_gate.py first",
            file=sys.stderr,
        )
        return None
    try:
        data = json.loads(gate_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"ERROR: {gate_path} unreadable: {exc}", file=sys.stderr)
        return None
    if not data.get("pass"):
        print(
            f"ERROR: pose gate failed: {data} — fix the scene, "
            "re-run scripts/pose_gate.py (do not loosen thresholds)",
            file=sys.stderr,
        )
        return None
    return data


def check_ckpt_pose_compat(ckpt_path, want_pose: bool) -> None:
    """Refuse a mode/checkpoint mis-pairing before anything is evaluated.

    final-review Important 1 (2026-11-24): `--pose` with a baseline
    checkpoint silently drops the pose feed, `--no-pose` with a pose
    checkpoint feeds zeros — both would still write a plausible-looking
    results.json. Success (None) means the checkpoint's config.json
    `input_features` agrees with `want_pose`; any mismatch (or a missing/
    unreadable config) raises SystemExit(2) with a clear error.
    """
    ckpt = Path(ckpt_path)
    cfg_path = None
    for cand in (ckpt / "config.json", ckpt / "pretrained_model" / "config.json"):
        if cand.is_file():
            cfg_path = cand
            break
    if cfg_path is None:
        print(
            f"ERROR: no config.json found at {ckpt}/config.json or "
            f"{ckpt}/pretrained_model/config.json — cannot verify "
            "pose/baseline compatibility",
            file=sys.stderr,
        )
        raise SystemExit(2)
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {cfg_path} unreadable: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    feats = cfg.get("input_features") or {}
    if isinstance(feats, str):  # some configs store it JSON-encoded
        feats = json.loads(feats)
    has_pose = "observation.pose" in feats
    if has_pose != bool(want_pose):
        flag = "--pose" if want_pose else "--no-pose"
        declares = (
            "a pose checkpoint (observation.pose in input_features)"
            if has_pose
            else "a baseline checkpoint (no observation.pose in input_features)"
        )
        print(
            f"ERROR: {flag} given but {cfg_path} declares {declares} — "
            "mode/checkpoint mis-pairing; refusing to run and write "
            "mislabeled results",
            file=sys.stderr,
        )
        raise SystemExit(2)


class PolicyRunner:
    """reset()/select_action(batch) adapter over load_policy's (policy, pre, post)."""

    def __init__(self, policy, pre, post):
        self.policy, self.pre, self.post = policy, pre, post

    def reset(self):
        self.policy.reset()

    def select_action(self, batch):
        return predict(self.policy, self.pre, self.post, batch)


def _render_policy(renderer, data) -> tuple[np.ndarray, np.ndarray]:
    renderer.update_scene(data, camera="overhead_cam")
    top = renderer.render()
    renderer.update_scene(data, camera="wrist_cam")
    wrist = renderer.render()
    return top, wrist


def _detect_side(sim, tag_id: int | None = None,
                 domain: str = "clean",
                 nrng: np.random.Generator | None = None) -> np.ndarray:
    """Side-path detection for the ACTIVE pool object's top tag (10D).

    tag_id override = wrong-pose control (drop-box tag id 12): same render
    cost, spatially plausible, visible~1, but content is the box, not the
    object. domain="hard" perturbs the side render too (honest detection
    degradation under sensory shift).
    """
    m, d = sim.model, sim.data
    if m.vis.global_.offwidth < SIDE_W:
        m.vis.global_.offwidth = SIDE_W
        m.vis.global_.offheight = SIDE_H
    rgb = render_side(m, d, "overhead_cam", width=SIDE_W, height=SIDE_H)
    if domain == "hard" and nrng is not None:
        rgb = _perturb(rgb, nrng)
    K = camera_K(m, "overhead_cam", SIDE_W, SIDE_H)
    if tag_id is None:
        tag_id = POOL_TAG_IDS[sim.active]
        return tag_pose_from_rgb(rgb, K, tag_id)
    return tag_pose_from_rgb(rgb, K, tag_id, tag_s_m=BOX_TAG_S_M)


def _detect_step(sim, pose_feed: str, domain: str,
                 nrng: np.random.Generator | None
                 ) -> tuple[np.ndarray | None, float | None]:
    """Pose-channel feed for one step: (pose_vec, err_mm or None).

    pose_feed: correct = object tag, err scored vs object GT;
               box     = drop-box tag (wrong content, err not scored);
               zero    = all-zero vector (visible=0), NO side render —
                         exactly the training drop convention.
    """
    if pose_feed == "off":
        return None, None  # baseline: no key, NO side render
    if pose_feed == "zero":
        return np.zeros(10, dtype=np.float32), None
    if pose_feed == "box":
        # Synthetic WRONG-content control: GT pose of the DROP-BOX floor tag
        # (id 12), visible=1 always, u,v projected like training. No detector
        # (the arm hovers over the box at home and occludes id12 in the
        # render, so a real detection would degenerate to visible=0).
        # Spatially plausible + always on, but the content is the box, not
        # the object — if the model uses pose CONTENT this should hurt.
        bid = sim.model.body("drop_box").id
        qw, qx, qy, qz = (float(v) for v in sim.model.body_quat[bid])
        x, y = sim.box_xy
        z = 0.005  # floor-tag height (box body z is fixed; xy+yaw vary)
        z_cam = max(0.45 - z, 1e-3)
        u = (POLICY_FX * x / z_cam + POLICY_CX) / POLICY_W
        v = (POLICY_FY * y / z_cam + POLICY_CY) / POLICY_H
        pose_vec = np.array(
            [x, y, z, qw, qx, qy, qz, 1.0, u, v], dtype=np.float32,
        )
        return pose_vec, None  # different target: object-GT error N/A
    pose_vec = _detect_side(sim, domain=domain, nrng=nrng)
    if pose_vec[7] != 1.0:
        return pose_vec, None
    gt = sim.data.geom_xpos[sim.tag_geom]
    return pose_vec, float(np.linalg.norm(pose_vec[:3] - gt) * 1000.0)


def _servo_substep(sim, goal: np.ndarray, target: np.ndarray,
                   servo_step: int) -> None:
    """One 50 Hz tick: slew goal -> kinematic arm hold + gripper actuator."""
    for i in range(6):
        delta = max(-servo_step, min(servo_step, int(target[i]) - int(goal[i])))
        goal[i] += delta
    sim._hold_arm(
        ticks_to_rad(goal[:5].astype(np.float64)),
        float(ticks_to_rad(int(goal[5]))),
    )
    if sim.attached:
        sim.carry()


def _maybe_attach(sim) -> None:
    """Honest grasp/release gate (Task 4): mirror collect's weld lifecycle.

    attach: closed jaws + object at TCP.  detach: jaws opened past
    GRIP_RELEASE_MIN (collect releases on the FIRST open tick — same
    semantics here, or the weld follows the retreating arm out of the box).
    """
    grip_q = float(sim.data.qpos[sim.qadr[5]])
    if sim.attached:
        if grip_q > GRIP_RELEASE_MIN:
            sim.detach()
        return
    if grip_q < GRIP_ATTACH_MAX and sim.in_gripper():
        sim.attach()


def _hold_step(sim, st: dict) -> bool:
    """Track in-box rest; True when inside the drop box for HOLD_STEPS."""
    obj = sim.data.xpos[sim.body]
    if not _in_box(float(obj[0]), float(obj[1]), float(obj[2]),
                   sim.z_box_rest, sim.box_xy):
        st["lift_steps"] = 0
        return False
    st["placed"] = True
    st["lift_steps"] += 1
    return st["lift_steps"] >= HOLD_STEPS


def _trial_loop(sim, renderer, runner, st: dict, errors: list,
                goal: np.ndarray, target: np.ndarray, *, pose_feed: str,
                domain: str, trial_seed: int,
                max_steps: int, task: str, device: str) -> None:
    """Policy-step loop; mutates st/errors/goal/target in place."""
    servo_step = MAX_STEP_TICKS // 2
    nrng = np.random.default_rng(trial_seed ^ 0x5EED) if domain == "hard" \
        else None
    for step in range(max_steps):
        st["steps"] = step + 1
        top, wrist = _render_policy(renderer, sim.data)
        if nrng is not None:
            top = _perturb(top, nrng)
            wrist = _perturb(wrist, nrng)
        state = sim.data.qpos[sim.qadr].astype(np.float32)
        pose_vec, err = _detect_step(sim, pose_feed, domain, nrng)
        if pose_vec is not None and pose_vec[7] == 1.0:
            st["hits"] += 1  # visible-bit, not err (box feed is visible
            # but unscored; zero feed is invisible)
        if err is not None:
            errors.append(err)
        batch = build_batch(top, wrist, state, task, device, pose=pose_vec)
        action = np.asarray(
            runner.select_action(batch), dtype=np.float64
        ).reshape(-1)
        target[:] = [rad_to_ticks(float(a)) for a in action]
        for _ in range(SERVO_SUBSTEPS):
            _servo_substep(sim, goal, target, servo_step)
        if not sim.finite():
            break
        _maybe_attach(sim)
        if np.linalg.norm(
            sim.data.xpos[sim.ids.tip] - sim.data.xpos[sim.body]
        ) < APPROACH_M:
            st["approached"] = True
        if sim.attached:
            st["grasped"] = True
        if _hold_step(sim, st):
            st["success"] = True
            break


def _trial_record(seed: int, st: dict, errors: list, pose_feed: str,
                  sim) -> dict:
    stage = (
        "place" if st["placed"]
        else "grasp" if st["grasped"]
        else "approach" if st["approached"]
        else "start"
    )
    # continuous placement metric: final object XY distance to box centre
    obj = sim.data.xpos[sim.body]
    drop_err_mm = float(np.hypot(
        float(obj[0]) - sim.box_xy[0], float(obj[1]) - sim.box_xy[1]
    ) * 1000.0)
    return {
        "seed": int(seed),
        "success": bool(st["success"]),
        "stage": stage,
        "pose_hit": bool(st["hits"] > 0) if pose_feed != "off" else None,
        # per-trial MEAN (spec's headline pose error is the pooled P50/P95
        # in _summarize — final-review Minor: don't call the mean "the" error)
        "pose_err_mean_mm": float(np.mean(errors)) if errors else None,
        "pose_hits": int(st["hits"]),
        "pose_steps": int(st["steps"]) if pose_feed != "off" else 0,
        "steps": int(st["steps"]),
        "drop_err_mm": drop_err_mm,
    }


def run_trial(sim, renderer, runner, *, pose_feed: str, domain: str,
              seed: int, max_steps: int, task: str,
              device: str) -> tuple[dict, list]:
    """One trial. Returns (trial record, per-step pose errors mm)."""
    rng = np.random.default_rng(seed)
    # same sampling distribution as collect (shape/size/colour)
    name = POOL[int(rng.integers(len(POOL)))]
    color = COLOR_NAMES[int(rng.integers(len(COLOR_NAMES)))]
    if name == "box":
        lo, hi = BOX_HALF_RANGE
        if rng.random() < 0.5:
            h = float(rng.uniform(lo, hi))
            sim.activate(name, box_half=(h, h, h), color=color)
        else:
            hx = float(rng.uniform(1.4 * lo, hi))
            hy = float(rng.uniform(lo, hx / 1.4))
            hz = float(rng.uniform(lo, hi))
            sim.activate(name, box_half=(hx, hy, hz), color=color)
    elif name == "cyl":
        sim.activate(name, cyl_r=float(rng.uniform(*CYL_R_RANGE)),
                     cyl_h=float(rng.uniform(*CYL_H_RANGE)), color=color)
    else:
        sim.activate(name, color=color)
    # language varies per trial (same templates as collect)
    if name == "box":
        sz = sim.model.geom("box_body").size
        shape_word = "cube" if abs(float(sz[0]) - float(sz[1])) < 0.004 else "block"
    else:
        shape_word = {"cyl": "cylinder", "prism": "prism"}[name]
    task = make_task(shape_word, color, rng)
    box_xy = _sample_box(rng)
    sim.set_box(*box_xy, yaw=float(rng.uniform(-math.pi, math.pi)))
    x, y, yaw = _sample_desktop(rng, box_xy)
    sim.place(x, y, yaw)
    runner.reset()
    goal = np.array(
        [rad_to_ticks(float(q)) for q in sim.q_home], dtype=np.int64
    )
    target = goal.copy()
    st = {
        "approached": False, "grasped": False, "placed": False,
        "success": False, "hits": 0, "lift_steps": 0, "steps": 0,
    }
    errors: list[float] = []
    _trial_loop(
        sim, renderer, runner, st, errors, goal, target,
        pose_feed=pose_feed, domain=domain, trial_seed=seed,
        max_steps=max_steps, task=task,
        device=device,
    )
    return _trial_record(seed, st, errors, pose_feed, sim), errors


def _make_sim_renderer() -> tuple[_Sim, mujoco.Renderer]:
    """_Sim + policy-frame renderer with a side-render-sized offscreen buffer."""
    sim = _Sim()
    # set BEFORE any renderer exists so the 640x480 policy renderer and the
    # 1600x1200 side renderer coexist on the same model
    sim.model.vis.global_.offwidth = max(
        int(sim.model.vis.global_.offwidth), SIDE_W
    )
    sim.model.vis.global_.offheight = max(
        int(sim.model.vis.global_.offheight), SIDE_H
    )
    return sim, mujoco.Renderer(sim.model, height=CAM_H, width=CAM_W)


def _summarize(results: list, all_errors: list, hits_total: int,
               pose_steps_total: int, seconds: float) -> dict:
    n = len(results)
    stage_counts = {s: 0 for s in STAGES}
    for r in results:
        stage_counts[r["stage"]] += 1
    return {
        "trials": n,
        "success_rate": (sum(r["success"] for r in results) / n) if n else 0.0,
        "stage_counts": stage_counts,
        "stage_reach": {
            # cumulative: reached grasp / reached lift (spec 分段成功率)
            "grasp": (
                (stage_counts["grasp"] + stage_counts["lift"]) / n
                if n else 0.0
            ),
            "lift": (stage_counts["lift"] / n) if n else 0.0,
        },
        "pose_hit_rate": (
            hits_total / pose_steps_total if pose_steps_total else None
        ),
        "pose_err_p50_mm": (
            float(np.percentile(all_errors, 50)) if all_errors else None
        ),
        "pose_err_p95_mm": (
            float(np.percentile(all_errors, 95)) if all_errors else None
        ),
        "n_pose_errors": len(all_errors),
        # continuous placement metric: final XY distance object -> box centre
        "drop_err_p50_mm": (
            float(np.percentile([r["drop_err_mm"] for r in results], 50))
            if results else None
        ),
        "drop_err_mean_mm": (
            float(np.mean([r["drop_err_mm"] for r in results]))
            if results else None
        ),
        "seconds": round(seconds, 1),
    }


def _write_results(out_dir: Path, payload: dict, summary: dict,
                   mode: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "results.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"{mode}: success_rate={summary['success_rate']:.2%} "
        f"hit_rate={summary['pose_hit_rate']} "
        f"p50={summary['pose_err_p50_mm']}mm p95={summary['pose_err_p95_mm']}mm "
        f"({summary['seconds']}s) -> {out_json}",
        flush=True,
    )
    return out_json


def _run_trials(sim, renderer, runner, *, mode: str, pose_feed: str,
                domain: str, trials: int, seed_base: int, max_steps: int,
                task: str, device: str, start: int = 0,
                results0: list | None = None, errors0: list | None = None,
                hits0: int = 0, pose_steps0: int = 0,
                flush=None) -> tuple[list, list, int, int]:
    """Run the trial loop; returns (results, errors, hits, pose_steps).

    `flush(results, errors, hits, pose_steps)` (if given) is called after
    EVERY trial so a mid-run crash keeps completed work on disk
    (final-review Minor: results were only written after all trials).
    """
    results: list[dict] = list(results0 or [])
    all_errors: list[float] = list(errors0 or [])
    hits_total = hits0
    pose_steps_total = pose_steps0
    for i in range(start, trials):
        rec, errs = run_trial(
            sim, renderer, runner,
            pose_feed=pose_feed, domain=domain, seed=seed_base + i,
            max_steps=max_steps, task=task, device=device,
        )
        rec["trial"] = i
        results.append(rec)
        all_errors.extend(errs)
        hits_total += rec["pose_hits"]
        pose_steps_total += rec["pose_steps"]
        if flush is not None:
            flush(results, all_errors, hits_total, pose_steps_total)
        print(
            f"[{mode}] trial {i + 1}/{trials}: success={rec['success']} "
            f"stage={rec['stage']} pose_hit={rec['pose_hit']} "
            f"drop={rec['drop_err_mm']:.0f}mm steps={rec['steps']}",
            flush=True,
        )
    return results, all_errors, hits_total, pose_steps_total


def run_eval(runner, *, pose_feed: str, domain: str, trials: int, out_dir,
             max_steps: int = 800,  # 16 s at 50 Hz (same budget as 400@25Hz)
             seed_base: int = 0, task: str = TASK,
             device: str = "cpu", gate: dict | None = None,
             ckpt_label: str | None = None, resume: bool = False) -> dict:
    """Run `trials` paired-seed rollouts; write out_dir/results.json.

    pose_feed: off | correct | zero | box.  domain: clean | hard.
    results.json is re-written after EVERY trial (crash loses at most the
    trial in flight), plus once more at the end.
    """
    out_dir = Path(out_dir)
    mode = "baseline" if pose_feed == "off" else f"pose_{pose_feed}"
    if domain == "hard":
        mode = f"{mode}_hard"
    start, results0, errors0, hits0, pose_steps0 = 0, [], [], 0, 0
    if resume:
        rj = out_dir / "results.json"
        if rj.is_file():
            prev = json.loads(rj.read_text(encoding="utf-8"))
            results0 = prev["trial_results"]
            # per-step errors are not persisted; only trial-level stats are.
            # zero/box feeds never score errors anyway; correct-feed resumes
            # report p50/p95 over the resumed portion only.
            errors0 = []
            hits0 = sum(r["pose_hits"] for r in results0)
            pose_steps0 = sum(r["pose_steps"] for r in results0)
            start = len(results0)
            print(f"resume: {start}/{trials} trials already on disk", flush=True)
    sim, renderer = _make_sim_renderer()
    t0 = time.time()

    def _flush(results, all_errors, hits_total, pose_steps_total) -> dict:
        summary = _summarize(
            results, all_errors, hits_total, pose_steps_total,
            time.time() - t0,
        )
        payload = {
            "mode": mode,
            "pose_feed": pose_feed,
            "domain": domain,
            "ckpt": ckpt_label,
            "task": task,
            "trials": len(results),  # honest on mid-run flush (== trials at end)
            "max_steps": max_steps,
            "seed_base": seed_base,
            "device": device,
            "detection": pose_feed in ("correct", "box"),
            "gate": gate,
            "trial_results": results,
            "summary": summary,
        }
        _write_results(out_dir, payload, summary, mode)
        return payload

    try:
        results, all_errors, hits_total, pose_steps_total = _run_trials(
            sim, renderer, runner, mode=mode, pose_feed=pose_feed,
            domain=domain,
            trials=trials, seed_base=seed_base, max_steps=max_steps,
            task=task, device=device, start=start, results0=results0,
            errors0=errors0, hits0=hits0, pose_steps0=pose_steps0,
            flush=_flush,
        )
    finally:
        renderer.close()

    # final write (authoritative end-of-run record)
    return _flush(results, all_errors, hits_total, pose_steps_total)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Closed-loop dodeca eval (baseline vs pose)"
    )
    ap.add_argument("--trials", type=int, default=50)
    # final-review Minor: no default — CKPT is eval_smolvla_so101's experiment,
    # a different experiment's model; wrong-dir default silently mislabels runs
    ap.add_argument(
        "--ckpt", required=True,
        help="policy checkpoint dir: either the dir containing config.json, "
             "or the parent dir of a pretrained_model/ subdir",
    )
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument(
        "--pose", dest="pose", action="store_true",
        help="feed observation.pose from side-path detection",
    )
    grp.add_argument(
        "--no-pose", dest="pose", action="store_false",
        help="baseline: omit observation.pose",
    )
    ap.set_defaults(pose=False)
    ap.add_argument(
        "--pose-feed", choices=["correct", "zero", "box"],
        default="correct",
        help="pose channel content when --pose: correct=object tag, "
             "zero=all-zero (training drop convention, no side render), "
             "box=drop-box tag id12 (wrong-content control)",
    )
    ap.add_argument(
        "--domain", choices=["clean", "hard"], default="clean",
        help="sensory domain: hard = contrast+brightness+noise on ALL "
             "cameras incl. the side detection render",
    )
    ap.add_argument("--max-steps", type=int, default=800)
    ap.add_argument(
        "--seed", type=int, default=0,
        help="seed base; trial i uses seed+i (paired across modes)",
    )
    ap.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
    )
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--resume", action="store_true",
                    help="continue from existing results.json in out_dir/mode")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # gate BEFORE any policy load / rollout (spec 反目标3)
    gate = check_gate()
    if gate is None:
        return 1
    print(
        f"gate OK: p95={gate['p95_mm']:.2f} mm "
        f"hit={gate['hit_rate']:.2f} n={gate['n']}"
    )

    # final-review Important 1 (2026-11-24): --pose/--no-pose must match the
    # checkpoint's declared input_features, else results.json misstates what
    # was evaluated. Exits 2 on mismatch (helper raises SystemExit).
    check_ckpt_pose_compat(args.ckpt, args.pose)

    pose_feed = args.pose_feed if args.pose else "off"
    mode = "baseline" if pose_feed == "off" else f"pose_{pose_feed}"
    if args.domain == "hard":
        mode = f"{mode}_hard"
    print(f"loading SmolVLA from {args.ckpt} on {args.device} "
          f"[feed={pose_feed} domain={args.domain}]")
    policy, pre, post = load_policy(args.ckpt, args.device)
    run_eval(
        PolicyRunner(policy, pre, post),
        pose_feed=pose_feed,
        domain=args.domain,
        trials=args.trials,
        out_dir=args.out / mode,
        max_steps=args.max_steps,
        seed_base=args.seed,
        task=args.task,
        device=args.device,
        gate=gate,
        ckpt_label=args.ckpt,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
