"""SmolVLA rollout in MuJoCo sim (no hardware).

Reuses the policy stack from eval_smolvla_so101.py (load/build/predict/
policy_worker) and swaps the hardware layer for so101_scene.xml:

  state : qpos of the 6 joints in the recorder's ticks_to_rad frame
  act   : goal ticks -> slew -> arm joints set kinematically in qpos,
          gripper through its position actuator (real squeeze on the cube)
  cams  : a render thread with a PRIVATE MjData snapshot (MuJoCo data is
          not thread-safe) produces overhead_cam + wrist_cam RGB at 30 Hz

Scene starts at the dataset home pose; red_cube sits at 0.24 0 like the
recorded task. Note: gripper joint range is [0, 1.745] rad while the real
arm's ticks_to_rad can go slightly negative when fully closed -- sim clamps
at 0 (closed), so gripper STATE is offset by up to ~0.3 rad vs training.

Usage:
  python scripts/sim_smolvla_so101.py            # live sim, 400 steps
  python scripts/sim_smolvla_so101.py --dry       # model-only check
"""
import argparse
import queue
import threading
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from eval_smolvla_so101 import (
    BUF_MAX,
    CAM_H,
    CAM_W,
    CKPT,
    EVAL_HZ,
    IDS,
    MAX_STEP_TICKS,
    PREFILL,
    TASK_DEFAULT,
    build_batch,
    load_policy,
    policy_worker,
    predict,
    rad_to_ticks,
    ticks_to_rad,
)

SCENE = str(Path(__file__).resolve().parents[1] / "assets" / "so101_mesh" / "so101_scene.xml")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")
# dataset first-frame median ticks (so101_pick_20261105_163600): in-distribution start
HOME_TICKS = np.array([2087, 2076, 2044, 2127, 1893, 2062], dtype=np.int64)


def render_worker(model, snap, top_arr, wrist_arr, stop, seq):
    """Render both scene cameras from a private MjData fed by snapshots."""
    rdata = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=CAM_H, width=CAM_W)
    cams = (("overhead_cam", top_arr), ("wrist_cam", wrist_arr))
    while not stop.is_set():
        with snap["lock"]:
            rdata.qpos[:] = snap["qpos"]
        mujoco.mj_forward(model, rdata)
        for cam, arr in cams:
            renderer.update_scene(rdata, camera=cam)
            arr[:] = renderer.render()
        seq[0] += 1
        time.sleep(1 / 30)


def make_sim():
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    adr = np.array([int(model.jnt_qposadr[model.joint(n).id]) for n in JOINTS])
    grip_act = model.actuator("gripper_act").id
    home = np.array([ticks_to_rad(t) for t in HOME_TICKS])
    grip_jid = model.joint("gripper").id  # jnt_range is joint-id indexed
    home[5] = np.clip(home[5], model.jnt_range[grip_jid][0],
                      model.jnt_range[grip_jid][1])
    data.qpos[adr] = home
    mujoco.mj_forward(model, data)
    return model, data, adr, grip_act


def live_sim(policy, pre, post, device, steps, task, ema, grip_hold):
    model, data, adr, grip_act = make_sim()
    nsub = max(1, round(0.02 / model.opt.timestep))
    stop = threading.Event()
    snap = {"qpos": data.qpos.copy(), "lock": threading.Lock()}
    top_arr = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
    wrist_arr = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
    seq = [0]
    cams = [threading.Thread(target=render_worker,
                             args=(model, snap, top_arr, wrist_arr, stop, seq),
                             daemon=True)]
    cams[0].start()

    state_box = {"state": data.qpos[adr].astype(np.float32).copy()}
    # sim replans hit ~2 s cold; 60 x 40 ms = 2.4 s of runway
    act_buf = queue.Queue(maxsize=max(BUF_MAX, 60))
    stats = {"infer_ms": [], "replans": [], "ema": ema}
    worker = threading.Thread(
        target=policy_worker,
        args=(policy, pre, post, device, task, top_arr, wrist_arr,
              state_box, act_buf, stop, stats),
        daemon=True)
    worker.start()

    print(f"prefill: waiting {PREFILL} actions ...", flush=True)
    t_wait = time.time()
    while act_buf.qsize() < PREFILL:
        if not worker.is_alive():
            raise RuntimeError("policy thread died during prefill")
        if time.time() - t_wait > 60:
            raise RuntimeError("policy prefill timeout")
        time.sleep(0.05)
    print(f"prefill OK ({act_buf.qsize()} actions buffered), sim running")

    dt = 1.0 / EVAL_HZ
    servo_dt = dt / 2
    servo_step = MAX_STEP_TICKS // 2
    goal = dict(zip(IDS, HOME_TICKS.tolist()))
    target = dict(goal)
    action = None
    hiccups = 0
    t0 = time.time()
    tick_ms = []
    try:
        for tick in range(steps * 2):
            loop_t = time.perf_counter()
            if any(not t.is_alive() for t in cams):
                print(f"render thread died at tick {tick}, stopping")
                break
            if not worker.is_alive():
                print(f"policy thread died at tick {tick}, stopping")
                break

            if tick % 2 == 0:
                try:
                    fresh = act_buf.get_nowait()
                except queue.Empty:
                    hiccups += 1
                    fresh = None
                if fresh is not None:
                    action = fresh
                    if grip_hold is not None:
                        if action[5] < -0.1:
                            stats["grip_counter"] = grip_hold
                            stats["grip_last"] = float(action[5])
                        elif stats.get("grip_counter", 0) > 0:
                            stats["grip_counter"] -= 1
                            action[5] = stats["grip_last"]
                    target = {sid: rad_to_ticks(float(action[k]))
                              for k, sid in enumerate(IDS)}

            pending = {}
            for sid in IDS:
                delta = max(-servo_step, min(servo_step, target[sid] - goal[sid]))
                if delta != 0:
                    goal[sid] += delta
                    pending[sid] = goal[sid]
            for k, sid in enumerate(IDS[:5]):  # arm: kinematic position hold
                data.qpos[adr[k]] = ticks_to_rad(goal[sid])
            data.ctrl[grip_act] = ticks_to_rad(goal[6])  # gripper: real actuator
            for _ in range(nsub):
                mujoco.mj_step(model, data)

            state_box["state"] = data.qpos[adr].astype(np.float32).copy()
            with snap["lock"]:
                snap["qpos"] = data.qpos.copy()

            if tick % 100 == 0 and action is not None:
                print(f"step {tick // 2}/{steps}  buf={act_buf.qsize()}  "
                      f"action {np.round(action, 2)}  "
                      f"cube z={data.xpos[model.body('red_cube').id][2]:.3f}")

            this_ms = (time.perf_counter() - loop_t) * 1000
            tick_ms.append(this_ms)
            time.sleep(max(0.0, t0 + (tick + 1) * servo_dt - time.time()))
        elapsed = time.time() - t0
        print(f"sim done: {steps} steps in {elapsed:.1f}s "
              f"({steps / elapsed:.1f} policy Hz, "
              f"{len(tick_ms) / elapsed if tick_ms else 0:.1f} servo Hz)")
        if tick_ms:
            print(f"timing: tick mean={np.mean(tick_ms):.1f}ms "
                  f"max={np.max(tick_ms):.1f}ms  buffer starve={hiccups}")
        if stats["replans"]:
            print(f"replan cost: n={len(stats['replans'])} "
                  f"mean={np.mean(stats['replans']):.0f}ms "
                  f"max={np.max(stats['replans']):.0f}ms")
        print(f"render frames: {seq[0]} ({seq[0] / elapsed:.1f} fps)")
        cube_z = data.xpos[model.body("red_cube").id][2]
        print(f"final cube z={cube_z:.3f} m (start 0.022; lifted >0.05 = success)")
        import cv2

        out = Path(__file__).resolve().parents[1] / "outputs"
        out.mkdir(exist_ok=True)
        cv2.imwrite(str(out / "sim_last_top.png"),
                    cv2.cvtColor(top_arr, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / "sim_last_wrist.png"),
                    cv2.cvtColor(wrist_arr, cv2.COLOR_RGB2BGR))
        print(f"frames saved to {out}")
    finally:
        stop.set()
        worker.join(timeout=2)
        for t in cams:
            t.join(timeout=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400, help="rollout length at 25 Hz")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--task", default=TASK_DEFAULT)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry", action="store_true", help="model-only check")
    ap.add_argument("--ema", type=float, default=None, metavar="ALPHA")
    ap.add_argument("--grip-hold", type=int, default=None, metavar="STEPS")
    args = ap.parse_args()

    print(f"loading SmolVLA from {args.ckpt} on {args.device}")
    policy, pre, post = load_policy(args.ckpt, args.device)
    print(f"policy loaded: chunk {policy.config.chunk_size}, task={args.task!r}")
    if args.dry:
        from eval_smolvla_so101 import dry_run
        dry_run(policy, pre, post, args.device, args.task)
        return
    live_sim(policy, pre, post, args.device, args.steps, args.task,
             args.ema, args.grip_hold)


if __name__ == "__main__":
    main()
