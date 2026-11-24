"""Camera capture worker process for record_web_so101.py.

Runs DSHOW capture + cvtColor OUTSIDE the teleop process: any camera work in
the control process (GIL + GC + USB traffic) makes the follower stutter. This
script is spawned as its own process and hands RGB frames to the parent via
shared memory.

One thread per camera: sequential blocking reads in a single loop halve each
device's rate (observed ~12fps/cam); parallel threads let both run at native
fps (~25-30) so the 25Hz recorder stops duplicating frames.

argv: top_name wrist_name shm_top shm_wrist shm_seq
Shared memory layout:
  shm_top / shm_wrist  CAM_W*CAM_H*3 uint8, RGB
  shm_seq              3 x int64: [top_seq, wrist_seq, stop_flag]
"""
import ctypes
import sys
import threading
import time
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory

import cv2
import numpy as np
from pygrabber.dshow_graph import FilterGraph

CAM_W, CAM_H = 640, 480
CAM_FPS = 30

# Per-DEVICE backend (keyed by device name, not top/wrist slot), measured:
#   DSJ-2062-309 (WRIST mount since 2026-11-19): DSHOW YUY2 25.7fps; FOURCC
#         MJPG after size/fps set -> 30.5fps. DSHOW order = pygrabber order.
#   "Web  Camera" (OVERHEAD mount since 2026-11-19): DSHOW ~9fps (YUY2
#         only); MSMF -> 21fps. MSMF enumeration order FLIPS between process
#         launches, so never open MSMF by raw index: grab a DSHOW reference
#         frame of the named device first, then keep whichever MSMF index
#         reproduces it (see open_msmf_matched).
CAM_BACKEND = {
    "DSJ-2062-309": cv2.CAP_DSHOW,
    "Web  Camera": cv2.CAP_MSMF,
}


def _set_mode(cap):
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    return cap


def dshow_ref_gray(idx):
    """One reference frame from a DSHOW device (order stable = pygrabber)."""
    cap = _set_mode(cv2.VideoCapture(idx, cv2.CAP_DSHOW))
    if not cap.isOpened():
        raise SystemExit(f"DSHOW ref open failed idx={idx}")
    time.sleep(0.4)
    for _ in range(30):
        ok, img = cap.read()
        if ok:
            cap.release()
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cap.release()
    raise SystemExit(f"DSHOW ref grab failed idx={idx}")


def open_msmf_matched(ref_gray, label):
    """Open the MSMF device whose frame matches ref (order flips per launch)."""
    for midx in range(4):
        cap = _set_mode(cv2.VideoCapture(midx, cv2.CAP_MSMF))
        if not cap.isOpened():
            continue
        time.sleep(0.4)
        ok, img = cap.read()
        if not ok:
            cap.release()
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = float(np.abs(g - ref_gray).mean())
        print(f"  msmf idx{midx} diff={diff:.1f}", flush=True)
        if diff < 30.0:
            return cap, midx
        cap.release()
    raise SystemExit(f"{label}: no MSMF index matched the DSHOW reference")


def attach(name):
    shm = SharedMemory(name=name)
    try:
        # we are a borrower, not the owner: keep the tracker out of our exit
        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:
        pass
    return shm


def grab_loop(i, cap, buf, seq):
    """Read one camera until stop flag; bump its own seq slot only."""
    while seq[2] == 0:
        ok, img = cap.read()
        if ok:
            buf[:] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            seq[i] += 1
        else:
            time.sleep(0.005)  # device hiccup: don't busy-spin


def main():
    top_name, wrist_name, n_top, n_wrist, n_seq = sys.argv[1:6]
    ctypes.windll.ole32.CoInitializeEx(None, 0)  # pygrabber needs COM
    shm_top, shm_wrist, shm_seq = attach(n_top), attach(n_wrist), attach(n_seq)
    seq = np.ndarray((3,), dtype=np.int64, buffer=shm_seq.buf)
    bufs = [
        (top_name, np.ndarray((CAM_H, CAM_W, 3), dtype=np.uint8, buffer=shm_top.buf)),
        (wrist_name, np.ndarray((CAM_H, CAM_W, 3), dtype=np.uint8, buffer=shm_wrist.buf)),
    ]
    caps = []
    threads = []
    try:
        devices = FilterGraph().get_input_devices()
        for slot, (name, _) in zip(("top", "wrist"), bufs):
            idx = next((j for j, n in enumerate(devices) if n == name), None)
            if idx is None:
                raise SystemExit(f"camera {name!r} not found; have: {devices}")
            backend = CAM_BACKEND[name]
            if backend == cv2.CAP_DSHOW:
                cap = _set_mode(cv2.VideoCapture(idx, cv2.CAP_DSHOW))
                if not cap.isOpened():
                    raise SystemExit(f"cannot open {name} (DSHOW idx={idx})")
                print(f"cam {slot}: {name!r} DSHOW idx={idx}", flush=True)
            else:
                # DSHOW is free for this device (held devices block MSMF too),
                # so take the reference before opening any MSMF candidate
                ref = dshow_ref_gray(idx)
                cap, midx = open_msmf_matched(ref, name)
                print(f"cam {slot}: {name!r} MSMF idx={midx} "
                      f"(matched against DSHOW idx={idx})", flush=True)
            caps.append(cap)
        # open both in main (COM), then run reads in parallel threads
        for i, (name, buf) in enumerate(bufs):
            t = threading.Thread(target=grab_loop, args=(i, caps[i], buf, seq),
                                 name=f"cam-{i}", daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()  # parent sets seq[2]=1 to stop
    finally:
        seq[2] = 1
        for t in threads:
            t.join(timeout=2.0)
        for cap in caps:
            cap.release()
        for shm in (shm_top, shm_wrist, shm_seq):
            shm.close()


if __name__ == "__main__":
    main()
