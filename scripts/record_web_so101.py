"""Web-driven teleop + demonstration recorder for SO-101 -> LeRobot dataset.

Control feel = teleop v2 exactly: the 50 Hz loop does serial I/O and nothing
else. All non-serial work lives outside it:

  * cameras run in a separate OS process (cam_worker.py) and publish RGB
    frames through shared memory -- camera capture/cvtColor in this process
    makes the follower stutter (GIL + USB traffic on the control thread)
  * dataset writes and episode video encoding run on a writer thread, so
    pressing STOP never freezes the arm

Drive everything from http://localhost:8790 (one REC button page).

Per recorded frame (25 Hz):
  observation.state  follower joint positions (rad)
  action             follower goal positions written this step (rad)
  observation.images.top / .wrist  640x480 RGB

Dataset: LeRobot format under data/so101_pick_<timestamp>.
"""
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # torch/OpenMP idle spin hurts the loop
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # local dataset load must not hit the hub

import numpy as np
import scservo_sdk as sms

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# libsvtav1 (default) made STOP take 10-30s per episode; h264 ultrafast
# encodes during capture (streaming) so save only flushes the container.
FAST_RGB = RGBEncoderConfig(vcodec="h264", crf=23, preset="ultrafast")

# ── hardware ────────────────────────────────────────────────────────────
LEADER, FOLLOWER, BAUD = "COM4", "COM3", 1_000_000
REG_TORQUE_EN, REG_GOAL_POS, REG_PRESENT_POS = 40, 42, 56
IDS = list(range(1, 7))
GRIP = 6
JOINTS = {1: (1, 0), 2: (1, 0), 3: (1, 0), 4: (1, 0), 5: (1, 0), 6: (1, 0)}
JNAMES = {1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex",
          4: "wrist_flex", 5: "wrist_roll", 6: "gripper"}
CALIB = "D:/sim2sim-soarm101/assets/gripper_calib.json"

# Physical mounts (verified by name-captured frames 2026-11-05):
#   DSJ-2062-309 sits OVERHEAD, "Web  Camera" is on the WRIST.
# Labels follow the view, not the old constants -- previously the streams
# were crossed vs so101_scene.xml overhead_cam/wrist_cam semantics.
# Mounts, user-confirmed 2026-11-19: DSJ-2062-309 = WRIST, "Web  Camera"
# (TWO spaces) = OVERHEAD. Reverse of the 11-05 note (rig was re-swapped).
CAM_TOP_NAME = "Web  Camera"
CAM_WRIST_NAME = "DSJ-2062-309"
CAM_W, CAM_H = 640, 480

DEADBAND, MAX_STEP = 3, 40
CTRL_HZ = 50.0
RECORD_FPS = 25
TASK = "pick up the cube and move it"
DATA_ROOT = Path("D:/sim2sim-soarm101/data")
RAD_PER_TICK = 2 * math.pi / 4096
PORT = 8790

state = {"recording": False, "saving": False, "pending_save": False,
         "episode": 0, "frames": 0, "started": None, "quit": False,
         "dataset": "", "done": False, "total_saved_frames": 0, "err": "",
         "tick_ms": 0, "hiccups": 0}


def open_chain(port_name):
    port = sms.PortHandler(port_name)
    if not (port.openPort() and port.setBaudRate(BAUD)):
        raise SystemExit(f"cannot open {port_name} @ {BAUD}")
    try:
        packet = sms.PacketHandler()
    except TypeError:
        packet = sms.PacketHandler(0)
    return port, packet


def read_all(port, packet):
    out = {}
    for sid in IDS:
        for attempt in range(10):
            pos, result, _ = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
            if result == sms.COMM_SUCCESS:
                out[sid] = pos
                break
            time.sleep(0.005)
        else:
            raise RuntimeError(f"read id={sid} failed ({result})")
    return out


def ticks_to_rad(t):
    return (t - 2048) * RAD_PER_TICK


def sync_read(reader):
    """One broadcast read for all 6 servos (vs 6 separate round trips).

    Each read2ByteTxRx costs ~2.8ms of Windows USB latency; 6 of them blew
    the 20ms tick budget and the follower stuttered. Same GroupSyncRead path
    lerobot's feetech driver uses on these STS3215s.
    """
    if reader.txRxPacket() != sms.COMM_SUCCESS:
        raise RuntimeError("sync read failed")
    return {sid: reader.getData(sid, REG_PRESENT_POS, 2) for sid in IDS}


def sync_write(writer, values):
    """One broadcast write, no status wait (result was ignored before too).

    values: {servo_id: goal_ticks}. Only ids present in the packet move, so
    the caller sends just the joints that stepped this tick.
    """
    writer.clearParam()
    for sid, pos in values.items():
        writer.addParam(sid, [sms.SCS_LOBYTE(int(pos)), sms.SCS_HIBYTE(int(pos))])
    if writer.txPacket() != sms.COMM_SUCCESS:
        raise RuntimeError("sync write failed")


PAGE = """<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8">
<title>SO-101 采集台</title>
<style>
  :root { --bg:#101215; --panel:#171a1f; --line:#262b33; --txt:#c9d1d9;
          --dim:#6b7280; --green:#3fb950; --red:#e5534b; --amber:#d29922; }
  * { box-sizing:border-box; }
  body { background:var(--bg); color:var(--txt); margin:0; padding:28px;
         font:14px/1.5 ui-monospace,Consolas,"Cascadia Mono",monospace; }
  h1 { font-size:15px; font-weight:600; letter-spacing:3px; color:#8b949e; margin:0 0 20px;
       display:flex; align-items:center; gap:14px; }
  h1 .live { font-size:10px; letter-spacing:2px; color:var(--green); border:1px solid #238636;
             padding:3px 10px; border-radius:10px; font-weight:normal; }
  .grid { display:grid; grid-template-columns:360px 1fr; gap:16px; max-width:1000px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:18px 20px; }
  .card h2 { font-size:11px; font-weight:normal; letter-spacing:2px; color:var(--dim);
             margin:0 0 14px; text-transform:uppercase; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th { color:var(--dim); font-weight:normal; text-align:right; padding:4px 6px;
       border-bottom:1px solid var(--line); }
  th:first-child, td:first-child { text-align:left; }
  td { padding:7px 6px; text-align:right; border-bottom:1px solid #1d2128;
       font-variant-numeric:tabular-nums; }
  tr:last-child td { border-bottom:none; }
  td.name { color:#8b949e; }
  td.good { color:var(--green); } td.bad { color:var(--red); }
  .side { display:flex; flex-direction:column; gap:16px; }
  .cams { display:flex; flex-direction:column; gap:12px; }
  .cam { display:flex; align-items:center; gap:14px; background:#12151a;
         border:1px solid var(--line); border-radius:8px; padding:13px 15px; }
  .led { width:10px; height:10px; border-radius:50%; background:#30363d; flex:none; }
  .led.on { background:var(--green); box-shadow:0 0 8px #3fb95099; animation:blink 1.6s infinite; }
  @keyframes blink { 50% { opacity:.4; } }
  .cam .t { flex:1; }
  .cam .n { color:#8b949e; font-size:11px; letter-spacing:1px; }
  .cam .fps { font-size:22px; font-variant-numeric:tabular-nums; color:#e6edf3; }
  .cam .fps small { font-size:11px; color:var(--dim); }
  .cam .meta { color:var(--dim); font-size:11px; text-align:right; line-height:1.6; }
  .rec-row { display:flex; align-items:center; gap:24px; }
  #rec { width:104px; height:104px; border-radius:50%; border:2px solid #7a2b2b; background:#3a1515;
         color:#e8a0a0; font-size:17px; cursor:pointer; letter-spacing:2px; flex:none;
         font-family:inherit; transition:border-color .15s; }
  #rec:hover { border-color:#a33; }
  #rec.on { background:#8a1f1f; color:#fff; border-color:#c04040; animation:pulse 1.2s infinite; }
  #rec:disabled { opacity:.35; cursor:not-allowed; animation:none; }
  @keyframes pulse { 50% { box-shadow:0 0 24px #c0404088; } }
  .stats { display:flex; gap:26px; flex-wrap:wrap; flex:1; }
  .stat .k { color:var(--dim); font-size:10px; letter-spacing:2px; margin-bottom:2px; }
  .stat .v { font-size:22px; color:#e6edf3; font-variant-numeric:tabular-nums; }
  .stat .v small { font-size:11px; color:var(--dim); }
  .stat .v.save { color:var(--amber); } .stat .v.rec { color:var(--red); }
  #quit { background:none; border:1px solid #30363d; color:var(--dim); padding:8px 16px;
          border-radius:6px; cursor:pointer; font:inherit; font-size:12px; margin-left:auto; }
  #quit:hover { border-color:#8b949e; color:#c9d1d9; }
  #err { grid-column:1/-1; color:var(--red); font-size:12px; min-height:15px; }
</style></head><body>
<h1>SO-ARM101 采集台 <span class="live">LIVE</span><button id="quit">退出并卸力矩</button></h1>
<div class="grid">
  <div class="card">
    <h2>舵机角度 · 实时 12.5 Hz</h2>
    <table>
      <tr><th>关节</th><th>主臂</th><th>从臂</th><th>Δ°</th></tr>
      <tbody id="jt"></tbody>
    </table>
  </div>
  <div class="side">
    <div class="card">
      <h2>视频流 · 状态</h2>
      <div class="cams">
        <div class="cam"><span class="led" id="led0"></span>
          <div class="t"><div class="n">TOP · Web Camera</div>
            <div class="fps"><span id="f0">--</span> <small>fps</small></div></div>
          <div class="meta">640×480<br><span id="s0">0</span> 帧</div>
        </div>
        <div class="cam"><span class="led" id="led1"></span>
          <div class="t"><div class="n">WRIST · DSJ-2062</div>
            <div class="fps"><span id="f1">--</span> <small>fps</small></div></div>
          <div class="meta">640×480<br><span id="s1">0</span> 帧</div>
        </div>
      </div>
    </div>
    <div class="card">
      <h2>录制</h2>
      <div class="rec-row">
        <button id="rec">REC</button>
        <div class="stats">
          <div class="stat"><div class="k">状态</div><div class="v" id="mode">待机</div></div>
          <div class="stat"><div class="k">本段</div>
            <div class="v"><span id="frames">0</span> <small>帧</small></div></div>
          <div class="stat"><div class="k">已录</div>
            <div class="v"><span id="eps">0</span> <small>段</small></div></div>
          <div class="stat"><div class="k">总帧</div><div class="v" id="tot">0</div></div>
        </div>
      </div>
    </div>
  </div>
  <div id="err"></div>
</div>
<script>
const JN = [['shoulder_pan','底座'],['shoulder_lift','肩'],['elbow_flex','肘'],
            ['wrist_flex','腕俯'],['wrist_roll','腕旋'],['gripper','夹爪']];
let lastSeq = [0, 0], lastT = 0, fps = [null, null];
const fmt = d => (d === null || d === undefined) ? '--' : d.toFixed(1);
function buildTable(joints) {
  const tb = document.getElementById('jt');
  tb.innerHTML = '';
  for (let i = 0; i < 6; i++) {
    const j = joints ? joints[i] : null;
    let d = '--', cls = '';
    if (j) {
      const dd = j.fol - j.lead;
      d = (dd >= 0 ? '+' : '') + dd.toFixed(1);
      cls = Math.abs(dd) > 3 ? 'bad' : 'good';
    }
    tb.insertAdjacentHTML('beforeend',
      '<tr><td class="name">' + JN[i][1] + '</td><td>' + (j ? fmt(j.lead) : '--') +
      '</td><td>' + (j ? fmt(j.fol) : '--') + '</td><td class="' + cls + '">' + d + '</td></tr>');
  }
}
async function poll() {
  try {
    const s = await (await fetch('/status')).json();
    document.getElementById('eps').textContent = s.episode;
    document.getElementById('tot').textContent = s.total_saved_frames;
    document.getElementById('frames').textContent = s.frames;
    buildTable(s.joints);
    const now = Date.now(), seq = s.cam_seq || [0, 0];
    if (lastT && now > lastT) {
      for (let i = 0; i < 2; i++) {
        const inst = (seq[i] - lastSeq[i]) / ((now - lastT) / 1000);
        if (inst >= 0 && inst < 200)
          fps[i] = fps[i] == null ? inst : fps[i] * 0.7 + inst * 0.3;
        document.getElementById('f' + i).textContent =
          fps[i] == null ? '--' : fps[i].toFixed(1);
        document.getElementById('s' + i).textContent = seq[i];
        document.getElementById('led' + i).classList.toggle('on', inst > 1);
      }
    }
    lastSeq = seq; lastT = now;
    const on = s.recording, saving = s.saving;
    document.getElementById('rec').classList.toggle('on', on);
    document.getElementById('rec').textContent = on ? 'STOP' : (saving ? '...' : 'REC');
    document.getElementById('rec').disabled = !!saving || !!s.done || !!s.no_arms;
    const m = document.getElementById('mode');
    m.className = 'v';
    if (s.done) m.textContent = '已退出';
    else if (saving) { m.textContent = '保存中'; m.classList.add('save'); }
    else if (on) { m.textContent = '录制中'; m.classList.add('rec'); }
    else if (s.no_arms) m.textContent = '无臂预览';
    else m.textContent = '待机';
    document.getElementById('err').textContent = s.err || '';
  } catch (e) {
    const m = document.getElementById('mode');
    m.textContent = '后端失联'; m.className = 'v rec';
  }
}
document.getElementById('rec').onclick = () => fetch('/toggle');
document.getElementById('quit').onclick = () => {
  if (confirm('退出采集?当前段会自动保存,力矩将卸除。')) fetch('/quit');
};
setInterval(poll, 400); poll();
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    frame_q = None

    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", PAGE.encode())
        elif self.path == "/status":
            self._send(200, "application/json", json.dumps(dict(state)).encode())
        elif self.path == "/toggle":
            if not state["saving"] and not state["done"]:
                if state["recording"]:
                    state["recording"] = False
                    state["saving"] = True
                    Handler.frame_q.put("save")
                else:
                    if state.get("no_arms"):
                        state["err"] = "no arms connected (--no-arms)"
                    else:
                        state["recording"] = True
                        state["frames"] = 0
                        state["started"] = time.time()
            self._send(200, "application/json", b"{}")
        elif self.path == "/quit":
            state["quit"] = True
            self._send(200, "application/json", b"{}")
        else:
            self._send(404, "text/plain", b"not found")


def writer_loop(dataset, frame_q):
    """Owns every dataset call: add_frame cheap, save_episode encodes video."""
    ep_frames = 0
    while True:
        item = frame_q.get()
        if item is None:
            break
        try:
            if item == "save":
                if ep_frames > 0:
                    dataset.save_episode()
                    state["total_saved_frames"] += ep_frames
                    state["episode"] += 1
                    print(f"[ep {state['episode']}] saved ({ep_frames} frames)")
                else:
                    print("empty episode discarded")
                ep_frames = 0
                state["saving"] = False
                state["started"] = None
            else:
                dataset.add_frame(item)
                ep_frames += 1
        except Exception as e:  # never die silently: the UI would hang on 保存中
            state["err"] = f"writer: {e}"
            state["saving"] = False
            state["recording"] = False
            print(f"writer error: {e}")


def main():
    with open(CALIB, encoding="utf-8") as f:
        _cal = json.load(f)
    GL, GF = _cal[LEADER], _cal[FOLLOWER]

    def connect(name):
        # power-on / USB re-enum often misses the first polls (-6 timeouts)
        last = None
        for i in range(15):
            p = pk = None
            try:
                p, pk = open_chain(name)
                read_all(p, pk)
                return p, pk
            except (SystemExit, RuntimeError, OSError) as e:
                last = e
                if p is not None:
                    try:
                        p.closePort()
                    except Exception:
                        pass
                print(f"{name}: {last} (retry {i + 1}/15)")
                time.sleep(1.0)
        raise SystemExit(f"{name} failed after 15 tries: {last}")

    no_arms = "--no-arms" in sys.argv
    state["no_arms"] = no_arms
    if no_arms:
        # UI preview without powered arms: skip serial entirely
        lead_port = fol_port = lead_pkt = fol_pkt = None
        lead_rd = fol_rd = fol_wr = None
        l0 = f0 = {sid: 2048 for sid in IDS}
        print("no-arms mode: page only, REC disabled")
    else:
        lead_port, lead_pkt = connect(LEADER)
        fol_port, fol_pkt = connect(FOLLOWER)
        # persistent sync groups: one broadcast tx per tick instead of
        # 12-18 per-servo round trips (each ~2.8ms USB latency)
        lead_rd = sms.GroupSyncRead(lead_port, lead_pkt, REG_PRESENT_POS, 2)
        fol_rd = sms.GroupSyncRead(fol_port, fol_pkt, REG_PRESENT_POS, 2)
        fol_wr = sms.GroupSyncWrite(fol_port, fol_pkt, REG_GOAL_POS, 2)
        for sid in IDS:
            lead_rd.addParam(sid)
            fol_rd.addParam(sid)
        l0 = sync_read(lead_rd)
        f0 = sync_read(fol_rd)
        for sid in IDS:
            fol_pkt.write1ByteTxRx(fol_port, sid, REG_TORQUE_EN, 1)
            fol_pkt.write2ByteTxRx(fol_port, sid, REG_GOAL_POS, f0[sid])
    target = dict(f0)

    existing = sorted(DATA_ROOT.glob("so101_pick_*"))
    if "--new" in sys.argv:
        existing = []  # fresh dataset requested
    if existing and (existing[-1] / "meta" / "info.json").exists():
        # continue the newest dataset: crash recovery keeps recorded episodes
        root = existing[-1]
        dataset = LeRobotDataset.resume(
            repo_id=root.name, root=root, rgb_encoder=FAST_RGB,
            streaming_encoding=True, encoder_threads=2)
        state["episode"] = int(dataset.meta.total_episodes)
        state["total_saved_frames"] = int(len(dataset))
        print(f"continue -> {root} ({state['episode']} episodes so far)")
    else:
        root = DATA_ROOT / f"so101_pick_{datetime.now():%Y%m%d_%H%M%S}"
        features = {
            "observation.images.top": {"dtype": "video", "shape": (CAM_H, CAM_W, 3),
                                       "names": ["height", "width", "channels"]},
            "observation.images.wrist": {"dtype": "video", "shape": (CAM_H, CAM_W, 3),
                                         "names": ["height", "width", "channels"]},
            "observation.state": {"dtype": "float32", "shape": (6,),
                                  "names": ["shoulder_pan", "shoulder_lift", "elbow_flex",
                                            "wrist_flex", "wrist_roll", "gripper"]},
            "action": {"dtype": "float32", "shape": (6,),
                       "names": ["shoulder_pan", "shoulder_lift", "elbow_flex",
                                 "wrist_flex", "wrist_roll", "gripper"]},
        }
        dataset = LeRobotDataset.create(
            repo_id=root.name, fps=RECORD_FPS, features=features,
            root=root, robot_type="so101", rgb_encoder=FAST_RGB,
            streaming_encoding=True, encoder_threads=2,
        )
    state["dataset"] = str(root)

    frame_q = queue.Queue()
    Handler.frame_q = frame_q
    writer = threading.Thread(target=writer_loop, args=(dataset, frame_q), daemon=True)
    writer.start()

    worker = None
    try:
        import numpy as _np
        from multiprocessing.shared_memory import SharedMemory
        shm_top = SharedMemory(create=True, size=CAM_W * CAM_H * 3)
        shm_wrist = SharedMemory(create=True, size=CAM_W * CAM_H * 3)
        shm_seq = SharedMemory(create=True, size=24)
        seq = _np.ndarray((3,), dtype=_np.int64, buffer=shm_seq.buf)
        seq[:] = 0
        top_arr = _np.ndarray((CAM_H, CAM_W, 3), dtype=_np.uint8, buffer=shm_top.buf)
        wrist_arr = _np.ndarray((CAM_H, CAM_W, 3), dtype=_np.uint8, buffer=shm_wrist.buf)
        worker = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("cam_worker.py")),
             CAM_TOP_NAME, CAM_WRIST_NAME, shm_top.name, shm_wrist.name, shm_seq.name])

        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"web UI  -> http://localhost:{PORT}")
        print(f"dataset -> {root}")

        ctrl_dt = 1.0 / CTRL_HZ
        every_nth = int(round(CTRL_HZ / RECORD_FPS))
        tick = 0
        fails = 0
        try:
            while not state["quit"]:
                t0 = time.time()
                if state["recording"] and worker.poll() is not None:
                    state["err"] = "camera worker exited"
                    state["recording"] = False
                    state["saving"] = True
                    frame_q.put("save")

                if lead_port is None:
                    tick += 1
                    if tick % 4 == 0:
                        state["cam_seq"] = [int(seq[0]), int(seq[1])]
                    time.sleep(ctrl_dt)
                    continue

                try:
                    lead = sync_read(lead_rd)
                    pending = {}
                    for sid in IDS:
                        if sid == GRIP:
                            norm = (lead[sid] - GL["closed_ticks"]) / (GL["open_ticks"] - GL["closed_ticks"])
                            norm = max(0.0, min(1.0, norm))
                            want = GF["closed_ticks"] + norm * (GF["open_ticks"] - GF["closed_ticks"])
                        else:
                            sign, off = JOINTS[sid]
                            want = f0[sid] + sign * (lead[sid] - l0[sid]) + off
                        step = max(-MAX_STEP, min(MAX_STEP, want - target[sid]))
                        if abs(want - target[sid]) > DEADBAND:
                            target[sid] += step
                            pending[sid] = target[sid]
                    if pending:
                        sync_write(fol_wr, pending)

                    tick += 1
                    if tick % 4 == 0:  # 12.5 Hz telemetry for the UI
                        fol_now = sync_read(fol_rd)
                        state["joints"] = [
                            {"n": JNAMES[s],
                             "lead": round(math.degrees(ticks_to_rad(lead[s])), 1),
                             "fol": round(math.degrees(ticks_to_rad(fol_now[s])), 1)}
                            for s in IDS]
                        state["cam_seq"] = [int(seq[0]), int(seq[1])]
                    if state["recording"] and tick % every_nth == 0 and seq[0] > 0 and seq[1] > 0:
                        rec_state = sync_read(fol_rd)
                        frame_q.put({
                            "task": TASK,
                            "observation.images.top": top_arr.copy(),
                            "observation.images.wrist": wrist_arr.copy(),
                            "observation.state": _np.array(
                                [ticks_to_rad(rec_state[s]) for s in IDS], dtype=_np.float32),
                            "action": _np.array(
                                [ticks_to_rad(target[s]) for s in IDS], dtype=_np.float32),
                        })
                        state["frames"] += 1
                except RuntimeError as e:
                    fails += 1
                    state["hiccups"] += 1
                    if fails == 1 or fails % 50 == 0:
                        print(f"serial hiccup x{fails}: {e}")
                    if fails >= 200:
                        raise
                    time.sleep(0.005)
                    continue
                fails = 0
                state["tick_ms"] = round((time.time() - t0) * 1000, 1)

                time.sleep(max(0.0, ctrl_dt - (time.time() - t0)))
        except KeyboardInterrupt:
            print("interrupted")
    finally:
        if state["recording"] and state["frames"] > 0:
            state["recording"] = False
            state["saving"] = True
            frame_q.put("save")
        if fol_port is not None:
            for sid in IDS:
                fol_pkt.write1ByteTxRx(fol_port, sid, REG_TORQUE_EN, 0)
            print("follower torque OFF")
        if worker is not None:
            try:
                from multiprocessing.shared_memory import SharedMemory
                shm_seq_np = np.ndarray((3,), dtype=np.int64, buffer=shm_seq.buf)
                shm_seq_np[2] = 1
                worker.wait(timeout=5)
            except Exception:
                worker.kill()
            for shm in (shm_top, shm_wrist, shm_seq):
                try:
                    shm.close()
                    shm.unlink()
                except Exception:
                    pass
        frame_q.put(None)
        writer.join(timeout=120)
        if lead_port is not None:
            lead_port.closePort()
            fol_port.closePort()
        state["done"] = True
        time.sleep(0.5)
        server.shutdown()
    print(f"done: {state['episode']} episodes -> {root}")


if __name__ == "__main__":
    main()
