"""ACT + SmolVLA action-level fusion on the real SO-101 follower.

Both policies observe the same frames/state; their 6-DoF outputs are fused
per policy tick:

    arm  (joints 0..4) = blend * ACT + (1 - blend) * SmolVLA
    gripper (joint 5)  = ACT by default (--grip-source smolvla to override)

Rationale: ACT showed decisive open/close grasp cycles but weaker scene
semantics; SmolVLA has language grounding but timed its grasps poorly.
Averaging the arm smooths both; the gripper stays sharp from one source.

Hardware layer (cameras, GroupSync IO, auto-home, 50 Hz servo interpolation,
torque safety) is shared with eval_smolvla_so101.py via import.

Usage:
  python scripts/eval_hybrid_so101.py --steps 3000 --ema 0.5
  python scripts/eval_hybrid_so101.py --dry
"""
import argparse
import queue
import threading
import time

import numpy as np
import torch

import eval_act_so101 as A
import eval_smolvla_so101 as S
from eval_smolvla_so101 import (  # shared hardware helpers
    BUF_MAX,
    EVAL_HZ,
    HOME_TICKS,
    IDS,
    MAX_STEP_TICKS,
    PREFILL,
    open_follower,
    rad_to_ticks,
    read_all,
    start_cameras,
    sync_read,
    sync_write,
    ticks_to_rad,
)

ACT_CKPT = "D:/sim2sim-soarm101/checkpoints/act_so101_pick_030000/pretrained_model"
SMOL_CKPT = S.CKPT


def fuse(act_a, smol_a, blend, grip_source):
    arm = blend * act_a[:5] + (1.0 - blend) * smol_a[:5]
    grip = act_a[5] if grip_source == "act" else smol_a[5]
    return np.concatenate([arm, [grip]]).astype(np.float32)


def live_hybrid(act_policy, act_pre, act_post, smol_policy, smol_pre, smol_post,
                device, steps, task, ema, blend, grip_source):
    import scservo_sdk as sms

    stop = threading.Event()
    cams = []
    smol_worker = None
    port = packet = None
    try:
        cams, top_arr, wrist_arr, top_seq, wrist_seq = start_cameras(stop)

        port, packet = open_follower()
        f0 = read_all(port, packet)
        goal = dict(f0)
        for sid in IDS:
            packet.write1ByteTxRx(port, sid, S.REG_TORQUE_EN, 1)
            packet.write2ByteTxRx(port, sid, S.REG_GOAL_POS, goal[sid])
        print(f"torque ON, holding {[goal[s] for s in IDS]}")

        fol_rd = sms.GroupSyncRead(port, packet, S.REG_PRESENT_POS, 2)
        fol_wr = sms.GroupSyncWrite(port, packet, S.REG_GOAL_POS, 2)
        for sid in IDS:
            fol_rd.addParam(sid)

        # auto-home (same as eval_smolvla_so101)
        print(f"auto-home -> {HOME_TICKS.tolist()}", flush=True)
        home = dict(zip(IDS, HOME_TICKS.tolist()))
        t_end = time.time() + 6
        while time.time() < t_end:
            pending = {}
            for sid in IDS:
                d = max(-40, min(40, home[sid] - goal[sid]))
                if d:
                    goal[sid] += d
                    pending[sid] = int(goal[sid])
            if not pending:
                break
            sync_write(fol_wr, pending)
            time.sleep(0.02)
        t_end = time.time() + 2
        while time.time() < t_end:
            pos = sync_read(fol_rd)
            if all(abs(pos[s] - home[s]) <= 8 for s in IDS):
                break
            time.sleep(0.05)
        f0 = sync_read(fol_rd)
        print(f"home reached: {[f0[s] for s in IDS]}")

        state_box = {"state": np.array([ticks_to_rad(f0[s]) for s in IDS],
                                       dtype=np.float32)}
        # SmolVLA async buffer (replan ~660 ms), ACT runs inline below
        act_buf = queue.Queue(maxsize=BUF_MAX)
        stats = {"infer_ms": [], "replans": [], "ema": None}
        smol_worker = threading.Thread(
            target=S.policy_worker,
            args=(smol_policy, smol_pre, smol_post, device, task,
                  top_arr, wrist_arr, state_box, act_buf, stop, stats),
            daemon=True)
        smol_worker.start()
        print(f"prefill: waiting {PREFILL} smolvla actions ...", flush=True)
        t_wait = time.time()
        while act_buf.qsize() < PREFILL:
            if not smol_worker.is_alive():
                raise RuntimeError("smolvla thread died during prefill")
            if time.time() - t_wait > 60:
                raise RuntimeError("smolvla prefill timeout")
            time.sleep(0.05)
        print(f"prefill OK ({act_buf.qsize()} smolvla actions buffered)")

        dt = 1.0 / EVAL_HZ
        servo_dt = dt / 2
        servo_step = MAX_STEP_TICKS // 2
        t0 = time.time()
        target = dict(goal)
        act_action = smol_action = None
        ema_prev = None
        hiccups = 0
        tick_ms, act_ms = [], []
        for tick in range(steps * 2):
            loop_t = time.perf_counter()
            if any(not t.is_alive() for t in cams):
                print(f"camera thread died at tick {tick}, stopping")
                break
            if not smol_worker.is_alive():
                print("smolvla thread died, stopping")
                break

            rec = sync_read(fol_rd)
            state_box["state"] = np.array([ticks_to_rad(rec[s]) for s in IDS],
                                          dtype=np.float32)
            if tick % 2 == 0:
                # ACT inline (fresh obs, ~5 ms)
                t_a = time.perf_counter()
                act_action = A.predict(
                    act_policy, act_pre, act_post,
                    A.build_batch(top_arr.copy(), wrist_arr.copy(),
                                  state_box["state"], device))
                act_ms.append((time.perf_counter() - t_a) * 1000)
                try:
                    smol_action = act_buf.get_nowait()
                except queue.Empty:
                    hiccups += 1  # hold last smolvla action
                if act_action is not None and smol_action is not None:
                    fused = fuse(act_action, smol_action, blend, grip_source)
                    if ema is not None:
                        arm = fused[:5].copy()
                        ema_prev = arm.copy() if ema_prev is None else (
                            ema * arm + (1.0 - ema) * ema_prev)
                        fused[:5] = ema_prev
                    target = {sid: rad_to_ticks(float(fused[k]))
                              for k, sid in enumerate(IDS)}
                elif act_action is not None:
                    target = {sid: rad_to_ticks(float(act_action[k]))
                              for k, sid in enumerate(IDS)}

            pending = {}
            for sid in IDS:
                d = max(-servo_step, min(servo_step, target[sid] - goal[sid]))
                if d:
                    goal[sid] += d
                    pending[sid] = int(goal[sid])
            sync_write(fol_wr, pending)

            if tick % 200 == 0 and act_action is not None:
                print(f"step {tick // 2}/{steps} buf={act_buf.qsize()} "
                      f"ACT {np.round(act_action, 2)} "
                      f"SMOL {np.round(smol_action, 2) if smol_action is not None else None}")

            this_ms = (time.perf_counter() - loop_t) * 1000
            tick_ms.append(this_ms)
            time.sleep(max(0.0, t0 + (tick + 1) * servo_dt - time.time()))
        elapsed = time.time() - t0
        stop.set()
        print(f"hybrid done: {steps} steps in {elapsed:.1f}s "
              f"({steps / elapsed:.1f} policy Hz, "
              f"{len(tick_ms) / elapsed if tick_ms else 0:.1f} servo Hz)")
        if tick_ms:
            print(f"timing: tick mean={np.mean(tick_ms):.1f}ms "
                  f"max={np.max(tick_ms):.1f}ms  smolvla starve={hiccups}")
        if act_ms:
            print(f"ACT infer mean={np.mean(act_ms):.1f}ms")
        print(f"camera frames: top={top_seq[0]} wrist={wrist_seq[0]}")
    finally:
        if port is not None:
            for sid in IDS:
                try:
                    packet.write1ByteTxRx(port, sid, S.REG_TORQUE_EN, 0)
                except Exception:
                    pass
            print("torque OFF")
            port.closePort()
        stop.set()
        if smol_worker is not None:
            smol_worker.join(timeout=2)
        for t in cams:
            t.join(timeout=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--act-ckpt", default=ACT_CKPT)
    ap.add_argument("--smol-ckpt", default=SMOL_CKPT)
    ap.add_argument("--task", default=S.TASK_DEFAULT)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--ema", type=float, default=None, metavar="ALPHA")
    ap.add_argument("--blend", type=float, default=0.5, metavar="A",
                    help="arm blend: A*ACT + (1-A)*SmolVLA (default 0.5)")
    ap.add_argument("--grip-source", choices=("act", "smolvla"), default="act")
    args = ap.parse_args()

    print(f"loading ACT from {args.act_ckpt}")
    act_policy, act_pre, act_post = A.load_policy(args.act_ckpt, args.device)
    print(f"loading SmolVLA from {args.smol_ckpt}")
    smol_policy, smol_pre, smol_post = S.load_policy(args.smol_ckpt, args.device)
    print(f"hybrid ready: blend={args.blend} grip={args.grip_source} "
          f"ema={args.ema}")

    if args.dry:
        top = np.random.randint(0, 255, (S.CAM_H, S.CAM_W, 3), dtype=np.uint8)
        state = np.zeros(6, dtype=np.float32)
        a = A.predict(act_policy, act_pre, act_post,
                      A.build_batch(top, top, state, args.device))
        b = S.predict(smol_policy, smol_pre, smol_post,
                      S.build_batch(top, top, state, args.task, args.device))
        print(f"ACT {np.round(a, 3)}  SmolVLA {np.round(b, 3)}  "
              f"fused {np.round(fuse(a, b, args.blend, args.grip_source), 3)}")
        print("dry OK")
        return

    live_hybrid(act_policy, act_pre, act_post,
                smol_policy, smol_pre, smol_post,
                args.device, args.steps, args.task, args.ema,
                args.blend, args.grip_source)


if __name__ == "__main__":
    main()
