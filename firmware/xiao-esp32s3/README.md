# XIAO ESP32-S3 firmware

Two PlatformIO projects for the XIAO ESP32-S3 Sense. Build and flash with
[uv](https://docs.astral.sh/uv/) (PlatformIO comes through `uvx`; the first build downloads
about 1 GB of ESP32 tools):

```bash
uvx --from platformio pio run -d firmware/xiao-esp32s3/<project> -t upload
```

## camera_test

Streams JPEG frames (320x240, about 28 fps) over the USB cable. Checks that the camera works.

```bash
uv run python firmware/xiao-esp32s3/camera_test/viewer.py --open   # http://127.0.0.1:8780/
```

## color_follow

The XIAO finds one colour in the camera image and walks the Bittle toward it, on its own: it
sends OpenCat commands down a wire to the dog's UART2 Grove socket. No laptop needed once set up.

| Target | Dog |
|---|---|
| far left / right | turns on the spot (`kvtL` / `kvtR`) |
| a little left / right | walks with a curve (`kwkL` / `kwkR`) |
| ahead, small | walks forward (`kwkF`) |
| ahead, big (close) | stands (`kbalance`) |
| lost 0.5 s / 3 s | stands / lies down (`d`) |

Default colour: amber (#F2AD37), any orange to golden yellow. Strong colours work; greys and
pastels match walls and shadows.

**Wiring**, dog UART2 socket (`GND +5V TX2(10) RX2(9)`, the end socket on the BiBoard) to the XIAO:

| Dog | XIAO |
|---|---|
| TX2 | D7 (RX) |
| RX2 | D6 (TX) |
| GND | GND |
| +5V | 5V, **only with the XIAO's USB unplugged** |

**Tuning over USB** with the same viewer (matched pixels show magenta). Type in the box on the
page:

| Command | Does |
|---|---|
| `p` / `g` | pause (dog rests) / go. The BOOT button toggles this too |
| `r 28 50 0.5 1 0.45` | colour range: hue min, hue max (degrees, may wrap through 0), saturation min, max, brightness min. Saved in flash |
| `o 0`..`o 3` | which image direction is the dog's right: 0 = +x, 1 = -x, 2 = down, 3 = up (camera turned 90 degrees). Saved in flash |

To find `o`: hold the colour to the dog's right and read `x=` on the page. It should be positive.

**Not yet checked on hardware:** the UART2 link itself. If the dog ignores the XIAO, the dog may
need `XS` (switch command input to the second UART) sent once over USB or Bluetooth.
