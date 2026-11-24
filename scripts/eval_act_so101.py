"""ACT policy rollout on the real SO-101 follower.

Loads the trained checkpoint, closes the loop at 25 Hz with the same camera /
servo conventions as record_web_so101.py:

  obs : top + wrist RGB (640x480) + follower joint positions (rad)
  act : follower goal positions (rad) -> raw ticks -> REG_GOAL_POS

No leader arm involved: the policy drives the follower directly.

Usage:
  python scripts/eval_act_so101.py                 # live rollout, 400 steps (16 s)
  python scripts/eval_act_so101.py --steps 500     # longer episode
  python scripts/eval_act_so101.py --dry           # model-only sanity check

Stop early with Ctrl+C; torque is always released in the finally block.
"""
import argparse
import math
import os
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

# Mounts, user-confirmed 2026-11-19: DSJ-2062-309 is ON THE WRIST,
# "Web  Camera" (TWO spaces) is OVERHEAD (reverse of the earlier note --
# the cameras were swapped on the rig at some point).
CAM_TOP_NAME = "Web  Camera"     # overhead (DSHOW ~9fps -> use MSMF)
CAM_WRIST_NAME = "DSJ-2062-309"  # wrist (DSHOW 30fps OK)
CAM_W, CAM_H = 640, 480

RAD_PER_TICK = 2 * math.pi / 4096
EVAL_HZ = 25.0
MAX_STEP_TICKS = 80  # per 25 Hz step ~= recorder's 40 ticks @ 50 Hz slew rate

CKPT = "D:/sim2sim-soarm101/checkpoints/act_so101_pick_020000/pretrained_model"
OBS_KEYS = ("observation.images.top", "observation.images.wrist")


def ticks_to_rad(t):
    return (t - 2048) * RAD_PER_TICK


def rad_to_ticks(r):
    return int(max(0, min(4095, round(r / RAD_PER_TICK + 2048))))


def sync_read(reader):
    """One broadcast exchange for all 6 servos (6 solo reads cost ~17ms)."""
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


def load_policy(ckpt_dir: str, device: str, ensemble: float | None = None,
                n_action: int | None = None):
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    cfg = ACTConfig.from_pretrained(ckpt_dir)
    cfg.device = device
    if ensemble is not None:
        # temporal ensembling: average overlapping chunk predictions, the
        # canonical ACT jitter smoother (chunk-boundary jumps + frame noise)
        cfg.temporal_ensemble_coeff = ensemble
    if n_action is not None:
        # execute only the first n actions of each chunk, then re-plan from a
        # fresh observation: tighter closed loop, faster error correction
        cfg.n_action_steps = n_action
    policy = ACTPolicy.from_pretrained(ckpt_dir, config=cfg)
    policy.to(device)
    policy.eval()
    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=ckpt_dir,
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, pre, post


def build_batch(top_u8, wrist_u8, state_rad, device):
    """uint8 HWC frames + rad state -> the dict contract the preprocessor eats."""
    def img(arr):
        t = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float() / 255.0
        return t.unsqueeze(0).to(device)

    return {
        "observation.images.top": img(top_u8),
        "observation.images.wrist": img(wrist_u8),
        "observation.state": torch.tensor(state_rad, dtype=torch.float32)
        .unsqueeze(0)
        .to(device),
    }


def predict(policy, pre, post, batch):
    obs = pre(batch)
    action = policy.select_action(obs)  # (1, 6) normalized
    action = post(action)  # (1, 6) rad
    return action.squeeze(0).cpu().numpy()


def dry_run(policy, pre, post, device):
    top = np.random.randint(0, 255, (CAM_H, CAM_W, 3), dtype=np.uint8)
    wrist = np.random.randint(0, 255, (CAM_H, CAM_W, 3), dtype=np.uint8)
    state = np.zeros(6, dtype=np.float32)
    for i in range(3):
        t0 = time.perf_counter()
        a = predict(policy, pre, post, build_batch(top, wrist, state, device))
        print(f"[dry {i}] action {np.round(a, 3)}  {(time.perf_counter() - t0) * 1000:.0f} ms")
    print("dry run OK: model path, pre/post processors, shapes all good")


def open_follower():
    port = sms.PortHandler(FOLLOWER)
    if not (port.openPort() and port.setBaudRate(BAUD)):
        raise SystemExit(f"cannot open {FOLLOWER} @ {BAUD}")
    try:
        packet = sms.PacketHandler()
    except TypeError:
        packet = sms.PacketHandler(0)
    return sms, port, packet


def read_all(sms, port, packet):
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

    Top = "Web  Camera" overhead (DSHOW ~9 fps -> live slot uses MSMF,
    located by a one-shot DSHOW reference frame; MSMF order flips every
    launch). Wrist = DSJ on DSHOW directly (30 fps). Cross-thread COM
    capture objects silently stop producing frames on this box, so all
    identification happens here before camera threads start.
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
        time.sleep(0.4)  # first frames are black/garbage on a fresh open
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
    """Open and read one camera in the SAME thread (avoids cross-thread COM)."""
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


def live_rollout(policy, pre, post, device, steps: int, ema: float | None,
                 grip_hold: int | None):
    import threading

    import cv2

    # first CUDA inference costs ~500ms; do it before torque engages so the
    # rollout does not start with a visible stall
    warm = build_batch(np.full((CAM_H, CAM_W, 3), 128, dtype=np.uint8),
                       np.full((CAM_H, CAM_W, 3), 128, dtype=np.uint8),
                       np.zeros(6, dtype=np.float32), device)
    predict(policy, pre, post, warm)

    sms, port, packet = open_follower()
    stop = threading.Event()
    cams = []
    goal = {}
    try:
        f0 = read_all(sms, port, packet)
        goal = dict(f0)  # hold current pose first: no jump when torque engages
        for sid in IDS:
            packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 1)
            packet.write2ByteTxRx(port, sid, REG_GOAL_POS, goal[sid])
        print(f"torque ON, holding {[goal[s] for s in IDS]}")

        fol_rd = sms.GroupSyncRead(port, packet, REG_PRESENT_POS, 2)
        fol_wr = sms.GroupSyncWrite(port, packet, REG_GOAL_POS, 2)
        for sid in IDS:
            fol_rd.addParam(sid)

        top_idx, wrist_idx = identify_cameras()
        top_arr = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
        wrist_arr = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
        top_seq, wrist_seq = [0], [0]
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

        policy.reset()
        dt = 1.0 / EVAL_HZ
        servo_dt = dt / 2  # 50 Hz goals, same rate as recording (removes staircase)
        servo_step = MAX_STEP_TICKS // 2  # 40 ticks per 20 ms, same slew as recorder
        t0 = time.time()
        ema_prev = None
        grip_counter = 0
        grip_last_closed = -0.32
        target = dict(goal)
        rec, action = None, None
        tick_ms, infer_ms, slow_steps = [], [], []
        for tick in range(steps * 2):
            loop_t = time.perf_counter()
            if any(not t.is_alive() for t in cams):
                print(f"camera thread died at tick {tick}, stopping")
                break

            if tick % 2 == 0:  # policy at 25 Hz; interpolate goals at 50 Hz
                rec = sync_read(fol_rd)
                state_rad = np.array([ticks_to_rad(rec[s]) for s in IDS], dtype=np.float32)
                batch = build_batch(top_arr.copy(), wrist_arr.copy(), state_rad, device)
                t_infer = time.perf_counter()
                action = predict(policy, pre, post, batch)
                infer_ms.append((time.perf_counter() - t_infer) * 1000)
                if ema is not None:
                    # smooth arm joints only: gripper must stay sharp, grasp
                    # timing is where smoothing kills the task
                    arm = action[:5].copy()
                    if ema_prev is None:
                        ema_prev = arm
                    else:
                        ema_prev = ema * arm + (1.0 - ema) * ema_prev
                    action[:5] = ema_prev

                if grip_hold is not None:
                    # gripper hold lock: once the policy closes, keep it closed
                    # for grip_hold steps -- chunk re-planning otherwise pops
                    # the gripper open mid-grasp ("夹爪时间太短")
                    if action[5] < -0.1:
                        grip_counter = grip_hold
                        grip_last_closed = float(action[5])
                    elif grip_counter > 0:
                        grip_counter -= 1
                        action[5] = grip_last_closed
                target = {sid: rad_to_ticks(float(action[k])) for k, sid in enumerate(IDS)}

            pending = {}
            for sid in IDS:
                delta = max(-servo_step, min(servo_step, target[sid] - goal[sid]))
                if delta != 0:
                    goal[sid] += delta
                    pending[sid] = int(goal[sid])
            sync_write(fol_wr, pending)

            if tick % 100 == 0 and rec is not None:
                err = [abs(goal[s] - rec[s]) for s in IDS]
                print(f"step {tick // 2}/{steps}  |goal-pos| ticks max {max(err)}  "
                      f"action {np.round(action, 2)}")

            this_ms = (time.perf_counter() - loop_t) * 1000
            tick_ms.append(this_ms)
            if this_ms > 20:
                slow_steps.append(tick)
            time.sleep(max(0.0, t0 + (tick + 1) * servo_dt - time.time()))
        elapsed = time.time() - t0
        print(f"rollout done: {steps} steps in {elapsed:.1f}s "
              f"({steps / elapsed:.1f} policy Hz, {len(tick_ms) / elapsed:.1f} servo Hz)")
        print(f"timing: tick mean={np.mean(tick_ms):.1f}ms max={np.max(tick_ms):.1f}ms "
              f"infer mean={np.mean(infer_ms):.1f}ms slow>20ms={len(slow_steps)}")
        print(f"camera frames: top={top_seq[0]} wrist={wrist_seq[0]} "
              f"({top_seq[0] / elapsed:.1f}/{wrist_seq[0] / elapsed:.1f} fps)")
    finally:
        for sid in IDS:
            try:
                packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 0)
            except Exception:
                pass
        print("torque OFF")
        stop.set()
        for t in cams:
            t.join(timeout=3)
        port.closePort()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400, help="rollout length at 25 Hz")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry", action="store_true", help="model-only check, no hardware")
    ap.add_argument("--ensemble", type=float, default=None, metavar="COEFF",
                    help="temporal ensemble coeff (e.g. 0.01), smooths jitter but slows loop")
    ap.add_argument("--ema", type=float, default=None, metavar="ALPHA",
                    help="EMA smoothing on output actions (e.g. 0.5), keeps 25 Hz")
    ap.add_argument("--n-action", type=int, default=None, metavar="N",
                    help="actions executed per chunk before re-planning (e.g. 25)")
    ap.add_argument("--grip-hold", type=int, default=None, metavar="STEPS",
                    help="hold gripper closed for N steps after a close (e.g. 75 = 3s)")
    args = ap.parse_args()

    print(f"loading policy from {args.ckpt} on {args.device}")
    policy, pre, post = load_policy(args.ckpt, args.device, args.ensemble, args.n_action)
    print(f"policy loaded: chunk {policy.config.chunk_size}, "
          f"n_action_steps {policy.config.n_action_steps}, "
          f"ensemble {policy.config.temporal_ensemble_coeff}")

    if args.dry:
        dry_run(policy, pre, post, args.device)
        return
    live_rollout(policy, pre, post, args.device, args.steps, args.ema, args.grip_hold)


if __name__ == "__main__":
    main()
