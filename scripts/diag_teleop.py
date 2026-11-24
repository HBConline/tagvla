"""Read-only teleop diagnostic: 25 s of leader/follower position telemetry.

NO writes, NO torque. Finds where "gripper spins / doesn't follow" comes from:
noise floor per id, which id tracks the gripper trigger, whether any servo's
reading jumps while nothing touches it (flaky wire/encoder).

Watch the console prompts; at the end also say WHERE the chaos was seen
(real arm vs MuJoCo window) -- that splits servo vs sim-display causes.

  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/diag_teleop.py
"""
import time

import scservo_sdk as sms

LEADER, FOLLOWER, BAUD = "COM4", "COM3", 1_000_000
REG_PRESENT_POS = 56
IDS = list(range(1, 7))
PHASES = [
    (5, "别动 (测噪声底线)"),
    (5, "捏放 leader 夹爪 3 次"),
    (5, "转 leader 腕roll 2 次"),
    (5, "弯 leader 肘 2 次"),
    (5, "别动"),
]


def open_chain(name):
    port = sms.PortHandler(name)
    if not (port.openPort() and port.setBaudRate(BAUD)):
        raise SystemExit(f"cannot open {name} @ {BAUD}")
    try:
        packet = sms.PacketHandler()
    except TypeError:
        packet = sms.PacketHandler(0)
    return port, packet


def read_all(port, packet):
    out = {}
    for sid in IDS:
        r = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
        pos, result = r[0], r[1]
        out[sid] = pos if result == sms.COMM_SUCCESS else -1
    return out


lead_port, lead_pkt = open_chain(LEADER)
fol_port, fol_pkt = open_chain(FOLLOWER)
print("columns: lead[1..6] fol[1..6]  (-1 = comm fail)")
phase_no = 0
t_start = time.time()
last_print = 0.0
phase_end = 0.0
noise = {("l", i): set() for i in IDS}
noise.update({("f", i): set() for i in IDS})

try:
    for dur, text in PHASES:
        phase_no += 1
        print(f"\n--- phase {phase_no} ({dur}s): {text} ---", flush=True)
        phase_end = time.time() + dur
        while time.time() < phase_end:
            lead = read_all(lead_port, lead_pkt)
            fol = read_all(fol_port, fol_pkt)
            if time.time() - last_print >= 0.2:
                last_print = time.time()
                lt = " ".join(f"{lead[i]:5d}" for i in IDS)
                ft = " ".join(f"{fol[i]:5d}" for i in IDS)
                print(f"L[{lt}]  F[{ft}]", flush=True)
            if phase_no in (1, 5):
                for i in IDS:
                    if lead[i] >= 0:
                        noise[("l", i)].add(lead[i])
                    if fol[i] >= 0:
                        noise[("f", i)].add(fol[i])
            time.sleep(0.05)
finally:
    lead_port.closePort()
    fol_port.closePort()

print("\n=== 噪声底线 (别动阶段每个 id 的取值个数, >2 = 抖/跳) ===")
for i in IDS:
    nl = len(noise[("l", i)])
    nf = len(noise[("f", i)])
    flag = "  <== 跳变!" if max(nl, nf) > 2 else ""
    print(f"  id{i}: leader {nl} 值, follower {nf} 值{flag}")
print("\n报我: 乱转发生在【真机】还是【MuJoCo 窗口】? 夹爪捏合时上面哪个 id 在动?")
