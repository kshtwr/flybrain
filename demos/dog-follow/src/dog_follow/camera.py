"""The camera on its own USB cable: a Grove Vision AI V2 that sends a JPEG of every frame.

Same cable and port as ``fly-pursuit --camera usb`` (whose SSCMA parser this reuses), but asks
for images (``AT+SAMPLE=-1``) instead of the face model's boxes, so the laptop can look for a
colour itself. Measured on a Bittle X (2026-12-01): about 11-12 images a second arrive at
921600 baud.
"""

from __future__ import annotations

import base64
import threading
import time

CMD_SAMPLE = b"AT+SAMPLE=-1\r"  # an image every frame, no model
CMD_INVOKE_IMG = b"AT+INVOKE=-1,0,0\r"  # model + image (fallback)
CMD_BREAK = b"AT+BREAK\r"


class FrameReader:
    """Feeds on bytes from the camera's port, keeps the newest JPEG."""

    def __init__(self):
        from fly_pursuit.usbcam import SSCMAParser

        self.parser = SSCMAParser(max_line=200_000)  # an image line is ~10-30 kB
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.t = 0.0
        self.frames = 0

    def feed(self, data: bytes, t: float) -> None:
        for obj in self.parser.feed(data):
            d = obj.get("data")
            img = d.get("image") if isinstance(d, dict) else None
            if isinstance(img, str) and img:
                try:
                    jpeg = base64.b64decode(img)
                except ValueError:
                    continue
                with self.lock:
                    self.jpeg, self.t = jpeg, t
                    self.frames += 1

    def latest(self) -> tuple[bytes | None, float]:
        with self.lock:
            return self.jpeg, self.t


class Camera:
    def __init__(self, port: str, reader: FrameReader, cmd: bytes):
        self.port, self.reader, self.cmd = port, reader, cmd
        self.ser = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    def start(self) -> None:
        from fly_pursuit import usbcam

        self.ser = usbcam.open_serial(self.port, usbcam.BAUD)
        usbcam._read_for(self.ser, usbcam.BOOT_WAIT_S, b"INIT@STAT")  # opening restarts it
        self.ser.write(self.cmd)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data = self.ser.read(max(1, self.ser.in_waiting or 0))
            except Exception as e:  # noqa: BLE001
                self.error = f"camera cable: {e}"
                return
            if data:
                self.reader.feed(data, time.monotonic())

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(1.0)
        if self.ser is not None:
            for f in (lambda: self.ser.write(CMD_BREAK), self.ser.close):
                try:
                    f()
                except Exception:  # noqa: BLE001, S110
                    pass


# ---- XIAO ESP32-S3 Sense running firmware/xiao-esp32s3/camera_test -------------------------
# Frames arrive on its USB port as  b"FRM!" | uint32 little-endian length | JPEG.  Lines that
# start with "# " in between are status text.

XIAO_MAGIC = b"FRM!"
ESPRESSIF_VID = 0x303A


def find_xiao_port() -> str | None:
    from serial.tools import list_ports

    for p in list_ports.comports():
        if p.vid == ESPRESSIF_VID:
            return p.device
    return None


class XiaoFrameReader:
    """Same interface as FrameReader (feed / latest / frames), for the XIAO's framing."""

    def __init__(self):
        self.buf = bytearray()
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.t = 0.0
        self.frames = 0

    def feed(self, data: bytes, t: float) -> None:
        import struct

        self.buf += data
        while True:
            i = self.buf.find(XIAO_MAGIC)
            if i < 0:
                del self.buf[: max(0, len(self.buf) - 3)]  # keep a possible partial magic
                return
            if len(self.buf) < i + 8:
                del self.buf[:i]
                return
            (n,) = struct.unpack_from("<I", self.buf, i + 4)
            if n > 500_000:  # not a real header
                del self.buf[: i + 4]
                continue
            if len(self.buf) < i + 8 + n:
                del self.buf[:i]
                return
            jpeg = bytes(self.buf[i + 8 : i + 8 + n])
            del self.buf[: i + 8 + n]
            if jpeg.startswith(b"\xff\xd8"):
                with self.lock:
                    self.jpeg, self.t = jpeg, t
                    self.frames += 1

    def latest(self) -> tuple[bytes | None, float]:
        with self.lock:
            return self.jpeg, self.t


class XiaoCamera:
    """The XIAO camera on its USB cable. Opening the port does not restart it."""

    def __init__(self, port: str, reader: XiaoFrameReader):
        self.port, self.reader = port, reader
        self.ser = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: str | None = None

    def start(self) -> None:
        import serial

        self.ser = serial.Serial(self.port, 115200, timeout=0.2)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data = self.ser.read(65536)
            except Exception as e:  # noqa: BLE001
                self.error = f"XIAO camera cable: {e}"
                return
            if data:
                self.reader.feed(data, time.monotonic())

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(1.0)
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:  # noqa: BLE001, S110
                pass


class XiaoTcpCamera(XiaoCamera):
    """The XIAO's frames over WiFi: ``tcp://HOST:PORT`` (camera_test serves
    tcp://192.168.4.1:8888 on its own network "flybrain-cam"). Reconnects if the link drops."""

    def __init__(self, url: str, reader: XiaoFrameReader):
        super().__init__(url, reader)
        host, _, port = url.split("://", 1)[1].rpartition(":")
        self.host, self.tcp_port = host, int(port)
        self.sock = None

    def _connect(self):
        import socket

        s = socket.create_connection((self.host, self.tcp_port), timeout=3)
        s.settimeout(0.5)
        return s

    def start(self) -> None:
        self.sock = self._connect()  # fail early (OSError) if the camera is not there
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:

        last = time.monotonic()
        while not self._stop.is_set():
            try:
                if self.sock is None:
                    self.sock = self._connect()
                    self.reader.buf.clear()
                    last = time.monotonic()
                data = self.sock.recv(65536)
                if not data:
                    raise ConnectionError("camera closed the connection")
                last = time.monotonic()
                self.reader.feed(data, last)
            except TimeoutError:
                if time.monotonic() - last > 3:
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
        if self._thread:
            self._thread.join(1.5)
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
