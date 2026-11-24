"""Manual 2-point calibration recorder (READ-ONLY).

Fixed 12-step sequence: every joint hand-bent to each mechanical limit.
At every prompt: bend BOTH arms (leader + follower mirrored), press Enter.
Ticks are read and logged; never writes any servo register, never touches
torque (2026-11-02 rule: motor-pressed calibration stays banned).

  cd /d D:\sim2sim-soarm101 && set "PYTHONUTF8=1" && D:\Miniconda3\python.exe scripts\calib_limits.py

Output: data/manual_calib/limits_<timestamp>.json with (label, rad_true,
ticks per arm). Offsets/scales are computed offline from two anchors:
  rad = scale*(t - t0)   solved per joint from (t_min,rad_min),(t_max,rad_max)
"""
import json
import time
from datetime import datetime
from pathlib import Path

from record_angles import (IDS, LEADER, FOLLOWER, NAMES, open_chain,
                           read_all)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "manual_calib"

# (name, model-min rad, model-max rad) -- from so101_scene.xml joint ranges
JOINTS = [
    ("shoulder_pan", -1.91986, 1.91986),
    ("shoulder_lift", -1.74533, 1.74533),
    ("elbow_flex", -1.69, 1.69),
    ("wrist_flex", -1.65806, 1.65806),
    ("wrist_roll", -2.74385, 2.84121),
    ("gripper", 0.0, 1.74533),
]

# step = (label, joint-index, rad_true)  rad_true = limit angle in model
STEPS = []
for jidx, (name, lo, hi) in enumerate(JOINTS):
    tag = name.replace("shoulder_", "s_").replace("wrist_", "w_")
    STEPS.append((f"{tag}_min", jidx, lo))
    STEPS.append((f"{tag}_max", jidx, hi))


def main():
    chains = {"leader": open_chain(LEADER), "follower": open_chain(FOLLOWER)}
    print("只读记录: 不发指令, 不碰扭矩。两臂同时掰(镜像)。")
    records = []
    try:
        for i, (label, jidx, rad) in enumerate(STEPS, 1):
            name, lo, hi = JOINTS[jidx]
            end = "最小限位" if rad == lo else "最大限位"
            print(f"\n[{i}/{len(STEPS)}] {name} 掰到{end} "
                  f"(模型角 {rad:+.4f} rad = {rad * 57.2958:+.1f}°) "
                  f"两臂都掰好再回车")
            try:
                input("  回车记录> ")
            except EOFError:
                break
            snap = {"label": label, "joint": name, "rad_true": rad,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            for tag, (port, packet) in chains.items():
                snap[tag] = read_all(port, packet)
                bad = [sid for sid in IDS if snap[tag][sid] is None]
                if bad:
                    print(f"  ! {tag} 读取失败 id={bad}, 重掰重记")
            records.append(snap)
            for tag in ("leader", "follower"):
                ticks = " ".join(f"{snap[tag][sid] or -1:5d}" for sid in IDS)
                print(f"  {tag}: {ticks}")
    except KeyboardInterrupt:
        print("\n中断, 保存已有记录")
    finally:
        for port, _ in chains.values():
            port.closePort()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"limits_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    print(f"\n=== {len(records)}/{len(STEPS)} 条 -> {path} ===")
    if len(records) < len(STEPS):
        print("步数不全, 不够两点定标。缺:",
              [s[0] for s in STEPS[len(records):]])


if __name__ == "__main__":
    main()
