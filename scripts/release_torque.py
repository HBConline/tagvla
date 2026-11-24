"""Release follower torque NOW and inspect servo health registers.

Use after any crashed teleop/calib run (viewer teardown segfaults skip cleanup).
Prints REG_TORQUE_LIMIT (38) and REG_TORQUE_EN (40) per servo: a stale torque
limit of 150 makes that joint limp/jittery under teleop.

  PYTHONUTF8=1 D:/Miniconda3/python.exe scripts/release_torque.py [COM3]
"""
import sys

import scservo_sdk as sms

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM3"
BAUD = 1_000_000
REG_TORQUE_LIMIT = 38   # 2 bytes, 0-1023
REG_TORQUE_EN = 40      # 1 byte
REG_PRESENT_POS = 56    # 2 bytes

port = sms.PortHandler(PORT)
assert port.openPort() and port.setBaudRate(BAUD), f"cannot open {PORT}"
try:
    packet = sms.PacketHandler()
except TypeError:
    packet = sms.PacketHandler(0)

for sid in range(1, 7):
    r = packet.write1ByteTxRx(port, sid, REG_TORQUE_EN, 0)
    _ = r[0]

print(f"{PORT}: torque OFF (all ids). registers:")
for sid in range(1, 7):
    rr = packet.read2ByteTxRx(port, sid, REG_TORQUE_LIMIT)
    lim, res_lim = rr[0], rr[1]
    rt = packet.read1ByteTxRx(port, sid, REG_TORQUE_EN)
    en, res_en = rt[0], rt[1]
    rp = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
    pos, res_pos = rp[0], rp[1]
    ok = "ok" if res_lim == res_en == res_pos == sms.COMM_SUCCESS else "COMM FAIL"
    warn = "  <-- stale limit!" if lim not in (1023, 1000) else ""
    print(f"  id{sid}: torque_limit={lim} torque_en={en} pos={pos} [{ok}]{warn}")

port.closePort()
