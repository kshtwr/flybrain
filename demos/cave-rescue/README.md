# Cave rescue

A Bittle X searches a cave for a person who waves, calls for help and is warm. Perception turns
sensor data into cues; a small decision layer fuses them and picks approach, back away from a
blast, clear an obstacle, or search; the **fly's pursuit circuit** from
[fly-pursuit](../fly-pursuit/README.md) (LC10a -> AOTU019 / AOTU025 -> DNa02, 265 neurons from
the FlyWire connectome) turns the fused bearing into a turn; the turn and speed pick a gait.

It runs in two places:

- **The simulated cave** (`--mock`): every sense (camera waving, microphone, thermal camera,
  range sensor, claw), boulders, darkness and a blast. Tests the decision logic and the steering.
- **The robot**: a Bittle X with a **XIAO ESP32-S3 Sense** camera on its head, plugged into the
  laptop by USB. Here the only sense is the camera: it looks for waving and checks the light.

## Run it

```bash
uv sync
uv run cave-rescue --mock --open                  # the simulated cave, live map in the browser
uv run cave-rescue --mock --benchmark 100         # which senses, which brains: tables
uv run cave-rescue --mock --trace 3               # one cave, step by step
uv run cave-rescue --watch --open                 # the camera only, no robot: wave at it
uv run flybrain-bittle ble-run -- uv run cave-rescue --ble BittleC0_SSP --open            # robot stands, shows what it would do
uv run flybrain-bittle ble-run -- uv run cave-rescue --ble BittleC0_SSP --i-have-space --open
```

In Flydeck the card is "Cave rescue". The dashboard (http://127.0.0.1:8771/) shows the cave map
(simulator) or the camera picture (robot), the brain's state and gait, where it thinks the person
is, and the DNa02 / AOTU019 / AOTU025 rates of the circuit's left and right halves.

`--brain` swaps the steering: `connectome` (default, mirror-averaged), `single-brain`,
`no-aotu019`, `rewired` (same cell types, shuffled), `random`, and three with no neurons:
`proportional`, `bang-bang` and `rule` (the original `cave_rescue.py` steering).

## The camera

The XIAO runs [`firmware/xiao-esp32s3/cave_cam`](../../firmware/xiao-esp32s3/cave_cam/README.md),
which sends 320 x 240 JPEGs over USB. The laptop finds its port by Espressif's USB id
(`--camera-port` to give it). Mount it on the head looking forward; if the picture is sideways,
`--rotate 90` (or 180, 270).

## What happens on the robot, 10 times a second

1. **See.** The newest frame becomes grayscale. Its mean brightness says bright / dim / dark
   ("too dark" is shown as a warning: the robot has no lamp).
2. **Wave?** `WaveDetector` keeps the centre of the pixels that changed since the last frame;
   motion whose left-right direction reverses at least 3 times in 16 frames is waving, and its
   position gives the bearing (60 degree field of view, + = left). Frames where more than half
   the picture changed are ignored. While the legs walk the whole picture moves, so it only looks
   while the dog stands.
3. **Decide.** A wave is remembered in the dog's own frame for 3 s. Remembered: approach,
   steered by the pursuit circuit. Not: search, which on the robot is **stand and look for 3 s,
   turn in place for 1.5 s**, and again.
4. **Gait.**

   | Action | Gait |
   |---|---|
   | turn above 60 deg/s | turn in place (`vtL`, `vtR`) |
   | turn above 25 deg/s | walk in a curve (`wkL`, `wkR`) |
   | slow (person off to the side) | crawl (`crF`) |
   | otherwise | walk (`wkF`) |

   A gait runs at least 1.2 s (`--min-gait-s`) before another is sent; stopping is sent at once.
   `--turn-sign -1` swaps left and right gaits.

Without `--i-have-space` the robot stands and the dashboard shows the gait it would send.

## Simulator scores

`uv run cave-rescue --mock --benchmark 40`, 40 caves per row. **These describe the simulator,
not the world**: its sensors, cave and gaits are made up.

With every sense, person in open view:

| Brain | Reached the person | Mean steps |
|---|---|---|
| connectome (mirror-averaged) | 100 % | 118 |
| single brain | 100 % | 162 |
| without AOTU019 | 100 % | 220 |
| rewired (same cell types, shuffled) | 0 % | - |
| random network | 0 % | - |
| proportional / bang-bang / rule (no neurons) | 100 % | 118-121 |

The fly's wiring matters (shuffled and random circuits never get there; the unaveraged brain and
the one without AOTU019 are slower), and the connectome steers as well as the tuned baselines,
not better, as in fly-pursuit's and dog-follow's benchmarks.

Which senses the rescue needs (connectome; person hidden behind boulders / in open view):

| Senses | Hidden | Open view |
|---|---|---|
| all | 100 % | 100 % |
| camera waving only | **0 %** | **0 %** |
| microphone only | 100 % | 100 % |
| thermal only | 0 % | 20 % |
| camera + microphone | 100 % | 100 % |

**Camera only fails in the simulator**: past 1.2 m the cave is dark, the waving can no longer be
seen, and the 3 s memory runs out before the dog arrives. The robot has only the camera, so on
the robot keep the room lit and the person in view. Adding a microphone (the XIAO Sense has one)
is the next step.

## Measured on the robot, and not

2026-12-05: `flybrain-bittle probe --ble BittleC0_SSP` on our Bittle X (firmware B10_250717)
passed (identify, IMU, joints). Its yaw read +2314 degrees lying still, so the brain counts up its
own turn commands instead of using the IMU heading.

**Not yet run**: the camera firmware (written, not compiled or flashed), the camera path on real
pictures, and the robot walking under this demo. The camera path has been run only on synthetic
frames in the tests (a hand waving on the left made the robot turn left).

## Files

| File | What it is |
|---|---|
| `src/cave_rescue/perception.py` | light, waving, sound, voice, thermal, obstacle cues |
| `src/cave_rescue/brain.py` | cue fusion and decisions; the pursuit circuit steers |
| `src/cave_rescue/gaits.py` | action -> gait, the gait sender, stand-and-look search |
| `src/cave_rescue/sim.py` | the simulated cave, the benchmark |
| `src/cave_rescue/camera.py` | the XIAO camera on USB |
| `src/cave_rescue/cli.py` | flags, the loop |
| `src/cave_rescue/flydeck.py` | the Flydeck card |
| `tests/test_cave_rescue.py` | `uv run pytest demos/cave-rescue` |
