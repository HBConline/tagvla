"""State-hub server for SO-ARM101 web viewer (stdlib only).

POST /state  : native MuJoCo viewer pushes {qpos, t}
GET  /ctrl   : native viewer polls the latest command array
POST /ctrl   : browser pushes command array (sliders / keys / presets)
GET  /events : browser SSE stream of viewer state @20 Hz

Static files + all responses carry COOP/COEP (multithreaded wasm).
If nothing pushes /state within 2 s, SSE reports live=false and the
page falls back to its local simulation.
"""
import json
import os
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
STATE = {"qpos": [], "t": 0.0, "stamp": 0.0}
CTRL = [0.0] * 6
PAUSE = {"flag": False}


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass

    def _reply(self, code=200, ctype="text/plain", body=b""):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        try:
            data = json.loads(raw)
        except Exception:
            self._reply(400)
            return
        if self.path.startswith("/state"):
            with LOCK:
                STATE["qpos"] = [float(x) for x in data.get("qpos", [])]
                STATE["t"] = float(data.get("t", 0.0))
                STATE["stamp"] = time.time()
            self._reply(200, body=b"ok")
        elif self.path.startswith("/ctrl"):
            with LOCK:
                if isinstance(data, dict):
                    CTRL[:] = [float(x) for x in data.get("ctrl", CTRL)][:6]
                    PAUSE["flag"] = bool(data.get("pause", False))
                else:
                    CTRL[:] = [float(x) for x in data][:6]
            self._reply(200, body=b"ok")
        else:
            self._reply(404)

    def do_GET(self):
        if self.path.startswith("/ctrl"):
            with LOCK:
                body = json.dumps(
                    {"ctrl": list(CTRL), "pause": PAUSE["flag"]}).encode()
            self._reply(200, "application/json", body)
            return
        if self.path.startswith("/events"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    with LOCK:
                        fresh = (time.time() - STATE["stamp"]) < 2.0
                        payload = json.dumps({
                            "qpos": STATE["qpos"],
                            "t": STATE["t"],
                            "live": fresh,
                        }).encode()
                    self.wfile.write(b"data: " + payload + b"\n\n")
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        super().do_GET()   # static files


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print(f"state-hub on http://127.0.0.1:{port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
