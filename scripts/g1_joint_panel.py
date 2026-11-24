"""G1 joint control panel.

Tk sliders drive every position actuator; the passive MuJoCo viewer renders
alongside. Starts from the "stand" keyframe; the 归位 button returns there.

Usage: python -I -u scripts/g1_joint_panel.py <scene.xml>
"""
import sys
import threading

import mujoco
import mujoco.viewer
import tkinter as tk
from tkinter import ttk

xml = sys.argv[1]
model = mujoco.MjModel.from_xml_path(xml)
data = mujoco.MjData(model)
if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

stand_q = data.qpos.copy()
# actuator i drives joint actuator_trnid[i][0]; hold via its ctrl channel
act_jid = [model.actuator_trnid[i][0] for i in range(model.nu)]
qadr = [model.jnt_qposadr[j] for j in act_jid]
jname = [model.joint(j).name for j in act_jid]
jrange = [model.jnt_range[j] for j in act_jid]

targets = [stand_q[a] for a in qadr]
lock = threading.Lock()

GROUPS = [
    ("左腿", lambda n: n.startswith("left_hip") or n.startswith("left_knee") or n.startswith("left_ankle")),
    ("右腿", lambda n: n.startswith("right_hip") or n.startswith("right_knee") or n.startswith("right_ankle")),
    ("腰", lambda n: n.startswith("waist")),
    ("左臂", lambda n: n.startswith("left_shoulder") or n.startswith("left_elbow") or n.startswith("left_wrist")),
    ("右臂", lambda n: n.startswith("right_shoulder") or n.startswith("right_elbow") or n.startswith("right_wrist")),
    ("左手", lambda n: n.startswith("left_hand")),
    ("右手", lambda n: n.startswith("right_hand")),
]


def reset_to_stand():
    with lock:
        for i in range(model.nu):
            targets[i] = stand_q[qadr[i]]
    for s in sliders:
        s.set(round(stand_q[qadr[s.act_i]], 3))


sliders = []


def tk_thread():
    # Tk window must be created and driven from the same thread (Windows).
    root = tk.Tk()
    root.title("G1 关节面板 — 滑条 = 关节目标角 (rad)")
    root.geometry("420x780+40+40")
    root.attributes("-topmost", True)
    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True)

    for tab_name, pred in GROUPS:
        frame = ttk.Frame(nb)
        nb.add(frame, text=tab_name)
        row = 0
        for i in range(model.nu):
            if not pred(jname[i]):
                continue
            lo, hi = jrange[i]
            if hi <= lo:
                lo, hi = -3.14, 3.14
            ttk.Label(frame, text=f"{jname[i].replace('_joint', '')}").grid(row=row, column=0, sticky="w", padx=4)
            s = tk.Scale(frame, from_=lo, to=hi, resolution=0.01, orient="horizontal", length=260,
                         command=lambda v, i=i: targets.__setitem__(i, float(v)))
            s.set(round(stand_q[qadr[i]], 3))
            s.grid(row=row, column=1, sticky="ew", padx=4, pady=1)
            s.act_i = i
            sliders.append(s)
            row += 1

    btns = ttk.Frame(root)
    btns.pack(fill="x", pady=4)
    ttk.Button(btns, text="归位 (stand)", command=reset_to_stand).pack(side="left", padx=8)
    ttk.Label(btns, text=f"actuators: {model.nu} | keyframe: {'stand' if model.nkey else '-'}").pack(side="left")
    root.mainloop()


threading.Thread(target=tk_thread, daemon=True).start()

viewer = mujoco.viewer.launch_passive(model, data)
print(f"panel up: {model.nu} actuators, {len(sliders)} sliders", flush=True)
while viewer.is_running():
    with lock:
        for i in range(model.nu):
            data.ctrl[i] = targets[i]
    mujoco.mj_step(model, data)
    viewer.sync()
