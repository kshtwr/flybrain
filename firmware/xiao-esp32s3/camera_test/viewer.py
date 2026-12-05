"""Show a XIAO camera stream (camera_test or color_follow) in a browser.

    uv run python firmware/xiao-esp32s3/camera_test/viewer.py            # finds the XIAO
    uv run python firmware/xiao-esp32s3/camera_test/viewer.py --port /dev/cu.usbmodem101

Open http://127.0.0.1:8780/ . --snapshot FILE also saves the latest frame to FILE.
The box on the page sends a line to the XIAO (color_follow: p, g, r ...); so does
GET /cmd?l=<line>.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import serial
from serial.tools import list_ports

MAGIC = b"FRM!"
ESPRESSIF_VID = 0x303A

state = {"jpeg": None, "frames": 0, "fps": 0.0, "status": [], "seq": 0}
link: dict[str, serial.Serial] = {}
cond = threading.Condition()


def find_port() -> str:
    for p in list_ports.comports():
        if p.vid == ESPRESSIF_VID:
            return p.device
    sys.exit("No XIAO (Espressif USB device) found. Is the USB-C cable plugged in?")


def note(line: str) -> None:
    print(line, flush=True)
    with cond:
        state["status"] = (state["status"] + [line])[-12:]


def reader(port: str, snapshot: str | None) -> None:
    s = serial.Serial(port, 115200, timeout=0.5)
    link["s"] = s
    buf = bytearray()
    t0, n0 = time.time(), 0
    while True:
        buf += s.read(65536) or b""
        while True:
            i = buf.find(MAGIC)
            # status text before the next frame
            text_end = i if i >= 0 else len(buf)
            if i < 0 and len(buf) > 3:
                text_end = len(buf) - 3  # keep a possible partial magic
            nl = buf.rfind(b"\n", 0, text_end)
            if nl >= 0:
                for line in bytes(buf[: nl + 1]).decode("utf-8", "replace").splitlines():
                    if line.startswith("# ") or line.strip().startswith("Hello"):
                        if " seen=" in line:  # per-frame status: keep only the latest
                            with cond:
                                state["live"] = line.strip()
                        else:
                            note(line.strip())
                del buf[: nl + 1]
                continue
            if i < 0 or len(buf) < i + 8:
                break
            (n,) = struct.unpack_from("<I", buf, i + 4)
            if n > 500_000:  # not a real frame: skip the magic
                del buf[: i + 4]
                continue
            if len(buf) < i + 8 + n:
                break
            jpeg = bytes(buf[i + 8 : i + 8 + n])
            del buf[: i + 8 + n]
            if not jpeg.startswith(b"\xff\xd8"):
                continue
            with cond:
                state["jpeg"] = jpeg
                state["frames"] += 1
                state["seq"] += 1
                if time.time() - t0 >= 2:
                    state["fps"] = (state["frames"] - n0) / (time.time() - t0)
                    t0, n0 = time.time(), state["frames"]
                cond.notify_all()
            if snapshot and state["frames"] % 10 == 1:
                with open(snapshot, "wb") as f:
                    f.write(jpeg)


PAGE = """<!doctype html><html><head><title>XIAO camera test</title><style>
body{font-family:system-ui;background:#111;color:#eee;text-align:center}
img{width:640px;max-width:95vw;image-rendering:pixelated;border:2px solid #444;margin-top:12px}
pre{text-align:left;display:inline-block;color:#9c9}</style></head><body>
<h2>XIAO ESP32-S3 Sense camera</h2><img src="/stream"><p id=s>waiting for frames...</p>
<p><b id=live></b></p>
<form onsubmit="fetch('/cmd?l='+encodeURIComponent(this.l.value));this.l.value='';return false">
<input name=l size=40 placeholder="p = pause, g = go, r 300 10 0.12 0.75 0.35 = range">
<button>send</button></form><pre id=log></pre><script>
setInterval(async()=>{const r=await (await fetch('/stats')).json();
document.getElementById('s').textContent=r.frames+' frames, '+r.fps.toFixed(1)+' fps, '+r.size+' bytes';
document.getElementById('live').textContent=r.live||'';
document.getElementById('log').textContent=r.status.join('\\n')},500)</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/stats":
            with cond:
                d = {k: state[k] for k in ("frames", "fps", "status")}
                d["live"] = state.get("live", "")
                d["size"] = len(state["jpeg"] or b"")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(d).encode())
        elif self.path.startswith("/cmd?l="):
            from urllib.parse import unquote_plus

            line = unquote_plus(self.path[len("/cmd?l=") :])
            if "s" in link:
                link["s"].write((line + "\n").encode())
                note(f"> {line}")
            self.send_response(204)
            self.end_headers()
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            seq = -1
            try:
                while True:
                    with cond:
                        cond.wait_for(lambda: state["seq"] != seq, timeout=5)
                        seq, jpeg = state["seq"], state["jpeg"]
                    if jpeg:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--port", help="serial port (default: first Espressif USB device)")
    ap.add_argument("--http-port", type=int, default=8780)
    ap.add_argument("--snapshot", help="also save the latest frame to this file")
    ap.add_argument("--open", action="store_true", help="open the page in a browser")
    a = ap.parse_args()
    port = a.port or find_port()
    print(f"reading {port}; open http://127.0.0.1:{a.http_port}/", flush=True)
    threading.Thread(target=reader, args=(port, a.snapshot), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.http_port), Handler)
    if a.open:
        import webbrowser

        webbrowser.open(f"http://127.0.0.1:{a.http_port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
