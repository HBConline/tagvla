"""Probe SO-101 follower arm on COM4: scan IDs, read present position (reg 56).
Read-only: no torque enable, no motion."""
import scservo_sdk as sms

PORT, BAUD = "COM4", 1_000_000
REG_PRESENT_POS = 56  # STS3215 12-bit present position

port = sms.PortHandler(PORT)
try:
    packet = sms.PacketHandler()
except TypeError:
    packet = sms.PacketHandler(0)

if not port.openPort():
    raise SystemExit(f"cannot open {PORT}")
if not port.setBaudRate(BAUD):
    raise SystemExit(f"cannot set baud {BAUD}")
print(f"port {PORT} @ {BAUD} open")

found = []
for sid in range(0, 16):
    model, result, error = packet.ping(port, sid)
    if result == sms.COMM_SUCCESS:
        found.append(sid)
        pos, r2, e2 = packet.read2ByteTxRx(port, sid, REG_PRESENT_POS)
        ok = "OK" if r2 == sms.COMM_SUCCESS else f"read-fail({r2})"
        print(f"  id={sid} model={model} pos={pos} {ok}")
print("found IDs:", found if found else "NONE — 检查舵机供电/接线/波特率")

port.closePort()
