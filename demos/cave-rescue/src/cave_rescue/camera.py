"""The XIAO ESP32-S3 Sense camera on its USB cable.

It runs either XIAO firmware in this repo; the parser takes both framings:

    firmware/xiao-esp32s3/cave_cam     FRAME <n>\\n<n bytes of JPEG>
    firmware/xiao-esp32s3/camera_test  FRM! <uint32 little-endian n> <n bytes of JPEG>
                                       (tested on a XIAO on a Bittle: about 28 frames a second)

Text lines starting with ``#`` are the firmware's own messages, printed here. The
laptop keeps the newest frame and turns it into a grayscale array for the perception code.
"""

from __future__ import annotations

import io
import threading
import time

import numpy as np

ESPRESSIF_VID = 0x303A  # the ESP32-S3's own USB port
MAX_FRAME = 200_000
BIN_MAGIC = b"FRM!"  # camera_test's binary header


class FrameParser:
    """Bytes in, whole JPEG frames out. Skips anything it does not understand."""

    def __init__(self):
        self.buf = bytearray()
        self.need: int | None = None
        self.messages: list[str] = []

    def feed(self, data: bytes) -> list[bytes]:
        self.buf += data
        out = []
        while True:
            if self.need is None:
                # camera_test: a binary header that may come before any newline
                m = self.buf.find(BIN_MAGIC)
                nl = self.buf.find(b"\n")
                if m >= 0 and (nl < 0 or m < nl):
                    if len(self.buf) < m + 8:
                        return out
                    n = int.from_bytes(self.buf[m + 4 : m + 8], "little")
                    del self.buf[: m + 8]
                    if 0 < n <= MAX_FRAME:
                        self.need = n
                    continue
                nl = self.buf.find(b"\n")
                if nl < 0:
                    if len(self.buf) > 4096:  # no header in sight: drop the junk
                        del self.buf[:-16]
                    return out
                line = bytes(self.buf[:nl]).strip()
                del self.buf[: nl + 1]
                if line.startswith(b"FRAME "):
                    try:
                        n = int(line[6:])
                    except ValueError:
                        continue
                    if 0 < n <= MAX_FRAME:
                        self.need = n
                elif line.startswith(b"#"):
                    self.messages.append(line.decode("utf-8", "replace"))
            else:
                if len(self.buf) < self.need:
                    return out
                frame = bytes(self.buf[: self.need])
                del self.buf[: self.need]
                self.need = None
                if frame[:2] == b"\xff\xd8":  # a JPEG starts so
                    out.append(frame)


def find_camera_port(skip: tuple[str | None, ...] = ()) -> str | None:
    """The first serial port with Espressif's USB id (the XIAO's own USB port)."""
    from serial.tools import list_ports

    for p in list_ports.comports():
        if p.vid == ESPRESSIF_VID and p.device not in skip:
            return p.device
    return None


def usb_ports() -> list[str]:
    from serial.tools import list_ports

    return [p.device for p in list_ports.comports() if p.vid is not None]


def to_gray(jpeg: bytes, rotate: int = 0, mirror: bool = False) -> np.ndarray:
    """JPEG -> 2-D uint8 array, turned ``rotate`` degrees clockwise, then flipped left-right if
    ``mirror``."""
    from PIL import Image

    img = Image.open(io.BytesIO(jpeg)).convert("L")
    if rotate:
        img = img.rotate(-rotate, expand=True)
    if mirror:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return np.asarray(img)


class XiaoCamera:
    """Reads frames in its own thread; ``latest()`` gives the newest one."""

    def __init__(self, port: str, baud: int = 921600):
        self.port, self.baud = port, baud
        self.parser = FrameParser()
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.t = 0.0
        self.frames = 0
        self.error: str | None = None
        self.ser = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        import serial  # pyserial

        self.ser = serial.Serial(self.port, self.baud, timeout=0.05)
        self._thread = threading.Thread(target=self._run, daemon=True, name="xiao-camera")
        self._thread.start()

    # Camera gone: keep waiting (the robot stands, blind) and say so every few seconds, so a
    # loose cable can be plugged back in without restarting the run.
    REMIND_S = 5.0

    def _run(self) -> None:
        import serial  # pyserial

        lost_at = None
        last_data = time.monotonic()
        while not self._stop.is_set():
            try:
                if self.ser is None:  # the XIAO restarted or the cable came loose: find it again
                    port = find_camera_port() or self.port
                    self.ser = serial.Serial(port, self.baud, timeout=0.05)
                    self.port, self.parser = port, FrameParser()
                    print(f"camera back on {port}", flush=True)
                data = self.ser.read(max(1, self.ser.in_waiting or 0))
                if data:
                    last_data = time.monotonic()
                elif time.monotonic() - last_data > 3.0:  # port open but silent: reopen it
                    last_data = time.monotonic()
                    raise OSError("no pictures for 3 s")
                lost_at = None
            except Exception as e:  # noqa: BLE001 - a pulled cable must not crash the loop
                t = time.monotonic()
                if lost_at is None or t - lost_at > self.REMIND_S:
                    gone = "" if lost_at is None else " (still gone: check the cable at both ends)"
                    lost_at = t
                    print(f"camera cable: {e}; waiting for it to come back{gone}", flush=True)
                try:
                    if self.ser is not None:
                        self.ser.close()
                except Exception:  # noqa: BLE001, S110
                    pass
                self.ser = None
                self._stop.wait(0.5)
                continue
            if data:
                self.feed(data, time.monotonic())

    def feed(self, data: bytes, t: float) -> None:
        for frame in self.parser.feed(data):
            with self.lock:
                self.jpeg, self.t = frame, t
                self.frames += 1
        while self.parser.messages:
            print(f"camera says: {self.parser.messages.pop(0)}", flush=True)

    def latest(self) -> tuple[bytes | None, float]:
        with self.lock:
            return self.jpeg, self.t

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1.0)
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:  # noqa: BLE001, S110 - best effort on the way out
                pass


class TcpCamera(XiaoCamera):
    """The same frames over WiFi: ``tcp://HOST:PORT`` (camera_test serves tcp://192.168.4.1:8888
    on its own network "flybrain-cam"). Reconnects if the link drops."""

    def __init__(self, url: str):
        super().__init__(url)
        hostport = url.split("://", 1)[1]
        host, _, port = hostport.rpartition(":")
        self.host, self.tcp_port = host, int(port)
        self.sock = None

    def _connect(self):
        import socket

        s = socket.create_connection((self.host, self.tcp_port), timeout=3)
        s.settimeout(0.5)
        return s

    def start(self) -> None:
        self.sock = self._connect()  # fail early (OSError) if the camera is not there
        self._thread = threading.Thread(target=self._run, daemon=True, name="xiao-wifi")
        self._thread.start()

    def _run(self) -> None:

        last_data = time.monotonic()
        while not self._stop.is_set():
            try:
                if self.sock is None:
                    self.sock = self._connect()
                    self.parser = FrameParser()
                    last_data = time.monotonic()
                data = self.sock.recv(65536)
                if not data:
                    raise ConnectionError("camera closed the connection")
                last_data = time.monotonic()
                self.feed(data, last_data)
                self.error = None
            except TimeoutError:
                if time.monotonic() - last_data > 3:  # silent link: start again
                    self._drop("no pictures for 3 s")
            except OSError as e:
                self._drop(str(e))

    def _drop(self, why: str) -> None:
        print(f"camera WiFi: {why}; reconnecting", flush=True)
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None
        self._stop.wait(1.0)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1.5)
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
