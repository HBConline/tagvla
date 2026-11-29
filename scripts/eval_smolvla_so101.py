"""SmolVLA rollout on the real SO-101 follower.

Same hardware conventions as eval_act_so101.py / record_web_so101.py:

  obs : top + wrist RGB (640x480) + follower joint positions (rad) + task text
  act : follower goal positions (rad) -> raw ticks -> REG_GOAL_POS

SmolVLA replan costs ~560 ms on a 3050 (flow-matching chunk of 50) while
pops are ~1 ms, so inference runs in a BACKGROUND thread that fills a
bounded action buffer; the servo loop runs a fixed 50 Hz and consumes the
buffer at 25 Hz. A replan stall is absorbed by the buffered actions.

Usage:
  python scripts/eval_smolvla_so101.py                # live, 400 steps (16 s)
  python scripts/eval_smolvla_so101.py --dry          # model-only check
  python scripts/eval_smolvla_so101.py --steps 100 --task "pick up the cube"

Ctrl+C always releases torque (finally block).
"""
import argparse
import math
import os
import queue
import threading
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import scservo_sdk as sms
import torch

# ── hardware (same conventions as record_web_so101.py) ──────────────────
FOLLOWER, BAUD = "COM3", 1_000_000
REG_TORQUE_EN, REG_GOAL_POS, REG_PRESENT_POS = 40, 42, 56
IDS = list(range(1, 7))

# Mounts, user-confirmed 2026-11-19: DSJ-2062-309 sits ON THE WRIST,
# "Web  Camera" (TWO spaces) is the OVERHEAD cam. This is the reverse of the
# 2026-11-05 note -- the cameras were swapped on the rig at some point.
CAM_TOP_NAME = "Web  Camera"     # overhead (DSHOW ~9fps -> use MSMF)
CAM_WRIST_NAME = "DSJ-2062-309"  # wrist (DSHOW 30fps OK)
CAM_W, CAM_H = 640, 480

RAD_PER_TICK = 2 * math.pi / 4096
EVAL_HZ = 50.0  # policy rate matches the 50 Hz dataset (2026-11-27)
MAX_STEP_TICKS = 80  # per 25 Hz step; servo loop halves it at 50 Hz
BUF_MAX = 40         # policy-thread buffer: 1.6 s of actions at 25 Hz
PREFILL = 25         # actions required before torque engages (1 s)

CKPT = "D:/sim2sim-soarm101/checkpoints/smolvla_so101_015000/pretrained_model"
TASK_DEFAULT = "pick up the cube and move it"
# dataset first-frame median ticks (so101_pick_20261105_163600): torque-off
# sag leaves the arm several sigma away (elbow +20 vs training std 1), which
# makes the policy deadlock with tiny in-place corrections
HOME_TICKS = np.array([2087, 2076, 2044, 2127, 1893, 2062], dtype=np.int64)


def ticks_to_rad(t):
    return (t - 2048) * RAD_PER_TICK


def rad_to_ticks(r):
    return int(max(0, min(4095, round(r / RAD_PER_TICK + 2048))))


def sync_read(reader):
    if reader.txRxPacket() != sms.COMM_SUCCESS:
        raise RuntimeError("sync read failed")
    return {sid: reader.getData(sid, REG_PRESENT_POS, 2) for sid in IDS}


def sync_write(writer, values):
    if not values:
        return
    writer.clearParam()
    for sid, pos in values.items():
        writer.addParam(sid, [sms.SCS_LOBYTE(int(pos)), sms.SCS_HIBYTE(int(pos))])
    if writer.txPacket() != sms.COMM_SUCCESS:
        raise RuntimeError("sync write failed")


def load_policy(ckpt_dir: str, device: str, n_action: int | None = None):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    cfg = SmolVLAConfig.from_pretrained(ckpt_dir)
    cfg.device = device
    if n_action is not None:
        # execute only the first N actions of each chunk, then re-plan from a
        # fresh observation: shorter reaction delay for grasp contact
        if not 1 <= n_action <= cfg.chunk_size:
            raise SystemExit(f"--n-action must be in [1, {cfg.chunk_size}]")
        cfg.n_action_steps = n_action
    policy = SmolVLAPolicy.from_pretrained(ckpt_dir, config=cfg)
    policy.to(device)
    policy.eval()
    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=ckpt_dir,
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


def build_batch(top_u8, wrist_u8, state_rad, task, device, pose=None):
    """Assemble one policy batch; optional pose = [x, y, z, visible] (4,).

    pose=None (baseline) omits the key entirely — SmolVLA's prepare_pose
    treats an undeclared/absent key as no-pose. A pose run passes the
    detector's 4-vector every step, including visible=0 zeros (the model's
    no-detection convention, same as training-time drops).
    """
    def img(arr):
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float() / 255.0
        return t.unsqueeze(0).to(device)

    batch = {
        "observation.images.camera1": img(top_u8),
        "observation.images.camera2": img(wrist_u8),
        "observation.state": torch.as_tensor(state_rad, dtype=torch.float32)
        .unsqueeze(0).to(device),
        "task": task,
    }
    if pose is not None:
        batch["observation.pose"] = torch.as_tensor(
            np.asarray(pose, dtype=np.float32)
        ).unsqueeze(0).to(device)
    return batch


def predict(policy, pre, post, batch):
    obs = pre(batch)
    action = policy.select_action(obs)  # pops chunk cache; replans when empty
    action = post(action)
    return action.squeeze(0).cpu().numpy()


def dry_run(policy, pre, post, device, task):
    top = np.random.randint(0, 255, (CAM_H, CAM_W, 3), dtype=np.uint8)
    wrist = np.random.randint(0, 255, (CAM_H, CAM_W, 3), dtype=np.uint8)
    state = np.zeros(6, dtype=np.float32)
    policy.reset()
    t = time.perf_counter()
    a = predict(policy, pre, post, build_batch(top, wrist, state, task, device))
    print(f"[dry] first chunk (replan): {(time.perf_counter() - t) * 1000:.0f} ms")
    t = time.perf_counter()
    for _ in range(10):
        a = predict(policy, pre, post, build_batch(top, wrist, state, task, device))
    print(f"[dry] 10 pops avg: {(time.perf_counter() - t) * 100:.1f} ms, "
          f"action {np.round(a, 3)}")
    print("dry run OK")


def policy_worker(policy, pre, post, device, task, top_arr, wrist_arr,
                  state_box, act_buf, stop, stats):
    """Produce actions as fast as the cache allows; BUF_MAX provides backpressure.

    Never pace at 25 Hz: an inline replan (~560 ms) would drag average
    production below the 25 Hz consumer and starve the buffer. Unpaced, one
    chunk of 50 costs replan + 49 cheap pops (~1 s) -> ~50 actions/s.
    """
    policy.reset()
    ema_prev = None
    while not stop.is_set():
        if act_buf.full():
            time.sleep(0.01)
            continue
        # fresh obs every pop -- this is the behavior the successful 80/120 s
        # runs used (obs pre-cache was tried and made the policy timid)
        top = top_arr.copy()
        wrist = wrist_arr.copy()
        state = state_box["state"].copy()
        t0 = time.perf_counter()
        action = predict(policy, pre, post,
                         build_batch(top, wrist, state, task, device))
        cost = (time.perf_counter() - t0) * 1000
        if cost > 100:  # cache empty -> full chunk replan
            stats["replans"].append(cost)
        stats["infer_ms"].append(cost)
        if stats["ema"] is not None:
            arm = action[:5].copy()
            ema_prev = arm.copy() if ema_prev is None else (
                stats["ema"] * arm + (1.0 - stats["ema"]) * ema_prev)
            action[:5] = ema_prev
        try:
            act_buf.put(action, block=False)
        except queue.Full:
            pass


def open_follower():
    port = sms.PortHandler(FOLLOWER)
    if not (port.openPort() and port.setBaudRate(BAUD)):
        raise SystemExit(f"cannot open {FOLLOWER} @ {BAUD}")
    try:
        packet = sms.PacketHandler()
    except TypeError:
        packet = sms.PacketHandler(0)
    return port, packet


def read_all(port, packet):
    out = {}
    for sid in IDS:
        for attempt in range(3):
            pos, result, _ = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
            if result == sms.COMM_SUCCESS:
                out[sid] = pos
                break
            time.sleep(0.002)
        else:
            raise RuntimeError(f"read id={sid} failed ({result})")
    return out


def identify_cameras():
    """Return (top_msmf_idx, wrist_dshow_idx).

    Top = "Web  Camera" overhead: DSHOW is ~9 fps so the live slot uses
    MSMF, located by matching a one-shot DSHOW reference frame (MSMF order
    flips every launch). Wrist = DSJ on DSHOW directly (30 fps).
    """
    import ctypes

    import cv2
    from pygrabber.dshow_graph import FilterGraph

    ctypes.windll.ole32.CoInitializeEx(None, 0)
    devices = FilterGraph().get_input_devices()
    if CAM_TOP_NAME not in devices or CAM_WRIST_NAME not in devices:
        raise SystemExit(f"cameras missing; have: {devices}")
    top_ref_idx = devices.index(CAM_TOP_NAME)   # Web, ref frame only
    wrist_idx = devices.index(CAM_WRIST_NAME)   # DSJ, live DSHOW slot
    ref = cv2.VideoCapture(top_ref_idx, cv2.CAP_DSHOW)
    ref.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    ref.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    img = None
    if ref.isOpened():
        time.sleep(0.4)
        for _ in range(30):
            ok, frame = ref.read()
            if ok:
                img = frame
                break
    ref.release()
    if img is None:
        raise SystemExit("cannot grab DSHOW reference from top camera")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    for midx in range(4):
        cap = cv2.VideoCapture(midx, cv2.CAP_MSMF)
        if not cap.isOpened():
            continue
        time.sleep(0.4)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            continue
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = float(np.abs(g - gray).mean())
        print(f"  msmf idx{midx} diff={diff:.1f}", flush=True)
        if diff < 30.0:
            return midx, wrist_idx
    raise SystemExit("no MSMF index matched the top camera")


def cam_loop(idx, backend, buf, counter, stop):
    import ctypes

    import cv2

    ctypes.windll.ole32.CoInitializeEx(None, 0)
    cap = cv2.VideoCapture(idx, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if not cap.isOpened():
        print(f"camera open FAILED idx={idx} backend={backend}", flush=True)
        return
    try:
        while not stop.is_set():
            ok, img = cap.read()
            if ok:
                buf[:] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                counter[0] += 1
            else:
                time.sleep(0.005)
    finally:
        cap.release()


def start_cameras(stop):
    import cv2

    top_idx, wrist_idx = identify_cameras()
    top_arr = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
    wrist_arr = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
    top_seq, wrist_seq = [0], [0]
    cams = []
    for idx, backend, buf, cnt in ((top_idx, cv2.CAP_MSMF, top_arr, top_seq),
                                   (wrist_idx, cv2.CAP_DSHOW, wrist_arr, wrist_seq)):
        t = threading.Thread(target=cam_loop, args=(idx, backend, buf, cnt, stop),
                             daemon=True)
        t.start()
        cams.append(t)
    t_wait = time.time()
    while top_seq[0] == 0 or wrist_seq[0] == 0:
        if any(not t.is_alive() for t in cams):
            raise RuntimeError("camera thread died during warmup")
        if time.time() - t_wait > 15:
            raise RuntimeError("camera warmup timeout (seq never advanced)")
        time.sleep(0.02)
    print(f"cameras live (top seq {top_seq[0]}, wrist seq {wrist_seq[0]})")
    return cams, top_arr, wrist_arr, top_seq, wrist_seq


def live_rollout(policy, pre, post, device, steps, task, ema, grip_hold):
    stop = threading.Event()
    cams = []
    worker = None
    port = packet = None
    try:
        cams, top_arr, wrist_arr, top_seq, wrist_seq = start_cameras(stop)

        port, packet = open_follower()
        f0 = read_all(port, packet)
        goal = dict(f0)
        for sid in IDS:
            packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 1)
            packet.write2ByteTxRx(port, sid, REG_GOAL_POS, goal[sid])
        print(f"torque ON, holding {[goal[s] for s in IDS]}")

        fol_rd = sms.GroupSyncRead(port, packet, REG_PRESENT_POS, 2)
        fol_wr = sms.GroupSyncWrite(port, packet, REG_GOAL_POS, 2)
        for sid in IDS:
            fol_rd.addParam(sid)

        # auto-home: slew to the dataset first-frame pose BEFORE the policy
        # sees anything (slow: 40 ticks / 20 ms, same rate as recording)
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
        # goal is at home now; wait for the PHYSICS to catch up before
        # reading the start state (immediate read catches it mid-travel)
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
        act_buf = queue.Queue(maxsize=BUF_MAX)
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
        print(f"prefill OK ({act_buf.qsize()} actions buffered)")

        dt = 1.0 / EVAL_HZ
        servo_dt = dt / 2
        servo_step = MAX_STEP_TICKS // 2
        t0 = time.time()
        target = dict(goal)
        action, rec = None, None
        hiccups = 0
        tick_ms = []
        for tick in range(steps * 2):
            loop_t = time.perf_counter()
            if any(not t.is_alive() for t in cams):
                print(f"camera thread died at tick {tick}, stopping")
                break
            if not worker.is_alive():
                print(f"policy thread died at tick {tick}, stopping")
                break

            rec = sync_read(fol_rd)
            state_box["state"] = np.array([ticks_to_rad(rec[s]) for s in IDS],
                                          dtype=np.float32)
            if tick % 2 == 0:  # consume one action at 25 Hz
                try:
                    fresh = act_buf.get_nowait()
                except queue.Empty:
                    hiccups += 1  # buffer starved: hold last target
                    fresh = None
                if fresh is not None:
                    action = fresh
                    if grip_hold is not None:
                        # only on FRESH policy output: mutating a stale action
                        # every servo tick would re-arm the counter forever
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
                    pending[sid] = int(goal[sid])
            sync_write(fol_wr, pending)

            if tick % 100 == 0 and action is not None:
                err = [abs(goal[s] - rec[s]) for s in IDS]
                print(f"step {tick // 2}/{steps}  buf={act_buf.qsize()}  "
                      f"|goal-pos| max {max(err)}  action {np.round(action, 2)}")

            this_ms = (time.perf_counter() - loop_t) * 1000
            tick_ms.append(this_ms)
            time.sleep(max(0.0, t0 + (tick + 1) * servo_dt - time.time()))
        elapsed = time.time() - t0
        stop.set()
        print(f"rollout done: {steps} steps in {elapsed:.1f}s "
              f"({steps / elapsed:.1f} policy Hz, "
              f"{len(tick_ms) / elapsed if tick_ms else 0:.1f} servo Hz)")
        if tick_ms:
            print(f"timing: tick mean={np.mean(tick_ms):.1f}ms "
                  f"max={np.max(tick_ms):.1f}ms  buffer starve={hiccups}")
        if stats["infer_ms"]:
            print(f"infer: mean={np.mean(stats['infer_ms']):.1f}ms "
                  f"replans={len(stats['replans'])}", flush=True)
        if stats["replans"]:
            print(f"replan cost: mean={np.mean(stats['replans']):.0f}ms "
                  f"max={np.max(stats['replans']):.0f}ms")
        print(f"camera frames: top={top_seq[0]} wrist={wrist_seq[0]}")
    finally:
        # torque release FIRST, then thread teardown
        if port is not None:
            for sid in IDS:
                try:
                    packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 0)
                except Exception:
                    pass
            print("torque OFF")
            port.closePort()
        stop.set()
        if worker is not None:
            worker.join(timeout=2)
        for t in cams:
            t.join(timeout=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400, help="rollout length at 25 Hz")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--task", default=TASK_DEFAULT, help="language instruction")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry", action="store_true", help="model-only check, no hardware")
    ap.add_argument("--n-action", type=int, default=50, metavar="N",
                    help="actions per chunk before re-planning. Keep at the "
                         "checkpoint default 50: this model plans a full 2 s "
                         "open-loop trajectory, so truncating (e.g. 20) "
                         "executes only the small head of every plan and "
                         "deadlocks in place")
    ap.add_argument("--ema", type=float, default=None, metavar="ALPHA",
                    help="EMA smoothing on arm joints (e.g. 0.3)")
    ap.add_argument("--grip-hold", type=int, default=None, metavar="STEPS",
                    help="hold gripper closed for N policy steps after close")
    args = ap.parse_args()

    print(f"loading SmolVLA from {args.ckpt} on {args.device}")
    policy, pre, post = load_policy(args.ckpt, args.device, n_action=args.n_action)
    print(f"policy loaded: chunk {policy.config.chunk_size}, "
          f"n_action_steps {policy.config.n_action_steps}, task={args.task!r}")

    if args.dry:
        dry_run(policy, pre, post, args.device, args.task)
        return
    live_rollout(policy, pre, post, args.device, args.steps, args.task,
                 args.ema, args.grip_hold)


if __name__ == "__main__":
    main()
