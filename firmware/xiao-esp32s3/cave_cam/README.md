# cave_cam: the XIAO ESP32-S3 Sense camera to the laptop over USB

Sends every camera frame (320 x 240 JPEG, up to ~12 a second) on the USB serial port as

```
FRAME <n>\n<n bytes of JPEG>
```

and its own messages as lines starting with `#`. [`demos/cave-rescue`](../../../demos/cave-rescue/README.md)
reads it (`src/cave_rescue/camera.py`).

**Status (2026-12-05): compiles with esp32 core 3.3.12 (353 KB, no warnings); not yet flashed or run.** The pin map is Seeed's `CAMERA_MODEL_XIAO_ESP32S3`.

## Flash it (Arduino IDE)

1. Boards Manager: install **esp32 by Espressif Systems**.
2. Board **XIAO_ESP32S3**; Tools > **PSRAM: OPI PSRAM**; Tools > **USB CDC On Boot: Enabled**.
3. Open `cave_cam.ino`, pick the XIAO's port (`/dev/cu.usbmodem...`), Upload.

Or with `arduino-cli`:

```bash
arduino-cli core install esp32:esp32
arduino-cli compile --fqbn esp32:esp32:XIAO_ESP32S3:PSRAM=opi firmware/xiao-esp32s3/cave_cam
arduino-cli upload  --fqbn esp32:esp32:XIAO_ESP32S3:PSRAM=opi -p /dev/cu.usbmodemXXXX firmware/xiao-esp32s3/cave_cam
```

Check it: `uv run cave-rescue --watch --open` shows the picture and the brightness.

Frame size, JPEG quality and the frame rate cap are constants at the top of the sketch.
