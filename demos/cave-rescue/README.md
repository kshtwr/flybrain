# Cave rescue

A Bittle X searches a cave for a person who waves, calls for help and is warm. Perception turns
sensor data into cues; a small decision layer fuses them and picks approach, back away from a
blast, clear an obstacle, or search; the **fly's pursuit circuit** from
[fly-pursuit](../fly-pursuit/README.md) (LC10a -> AOTU019 / AOTU025 -> DNa02, 265 neurons from
the FlyWire connectome) turns the fused bearing into a turn; the turn and speed pick a gait.

It runs in two places:

- **The simulated cave** (`--mock`): every sense (camera waving, hearing, thermal camera,
  target smell, hazard smell, range sensor, claw), boulders, darkness, a gas leak and a blast.
  Tests the decision logic and the steering.
- **The robot**: a Bittle X with a **XIAO ESP32-S3 Sense** camera on its head, plugged into the
  laptop by USB. Here the only sense is the camera: it looks for waving and checks the light.

## Run it

```bash
uv sync
uv run cave-rescue --mock --open                  # the simulated cave, live map in the browser
uv run cave-rescue --mock --benchmark 100         # which senses, which brains: tables
uv run cave-rescue --mock --trace 3               # one cave, step by step
uv run cave-rescue --mock --senses hearing+smell  # no eyes: two ears and two antennae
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

## Hearing, target smell and hazard smell (simulator)

The sensor models come from [disaster-navigation](../disaster-navigation/README.md) (`sim.py`),
adapted to the cave's metres and round boulders:

| Sense | Model | What the brain does with it |
|---|---|---|
| **Hearing** | The person calls in pulses (8 of every 24 ticks). Level = 0.72 per boulder in the way / (1 + 0.64 x distance in m), split between the ears as (1 +- sin(bearing)) / 2, plus noise | `stereo_cue`: sin(bearing) = (left - right) / (left + right) gives a "help" cue, fused with the others and steered toward by the pursuit circuit. Two ears give the side, not front from back |
| **Target smell** | The person's scent = exp(-walking distance / 3 m), the walking distance found on a 10 cm grid around the boulders (so it flows round rocks, not through them) | With no other cue: walk on, turned toward the antenna that smells more; when the scent gets weaker, turn about 80 degrees and try again |
| **Hazard smell** | A gas leak near the route: (1 - walking distance / 1 m)^2 within 1 m. Every tick in gas adds concentration x 0.1 s to the **dose**, smelled or not | While there is gas, bend the path further away from the antenna that smells more (up to 92 degrees), straighten out slowly in clear air; above 0.6, back out |

**Two antennae, not one nose.** disaster-navigation reads one value per smell. With one value the
dog knew the gas was getting stronger but not on which side, bent into it half the time and
breathed *more* gas with the hazard sense than without it (dose 2.04 vs 1.88). The cave reads each
smell at two points 12 cm ahead of the body and 16 cm apart, as a fly compares its two antennae.

Smell is plain code: the pursuit circuit steers only toward the fused bearing of waving, hearing
and heat. A brain whose circuit cannot steer can still sniff its way to the person (the shuffled
wiring reaches 6 % of caves with every sense, 0 % without smell).

## Simulator scores

`uv run cave-rescue --mock --benchmark 100`, 100 caves per row (2026-12-05). **These describe the
simulator, not the world**: its sensors, cave and gaits are made up. The hazard-smell settings
were chosen on caves 0-29 and checked on caves 100-199, which they had not seen: reached 100 % /
100 %, dose 0.11 / 0.07 (hidden / open view).

Which senses the rescue needs (connectome; person hidden behind boulders / in open view; gas
dose in concentration-seconds):

| Senses | Reached, hidden | Reached, open | Gas dose, hidden | Gas dose, open | Mean steps, hidden |
|---|---|---|---|---|---|
| all | 100 % | 100 % | **0.12** | **0.07** | 148 |
| all but hazard smell | 100 % | 100 % | 1.88 | 1.75 | 125 |
| camera waving only | **0 %** | **0 %** | 0.02 | 18.64 | - |
| hearing only | 100 % | 100 % | 1.87 | 1.75 | 125 |
| thermal only | 0 % | 21 % | 0.00 | 0.24 | - |
| target smell only | 100 % | 100 % | 2.97 | 2.71 | 196 |
| hearing + both smells (no eyes) | 100 % | 100 % | 0.12 | 0.07 | 149 |

- **Hearing** alone finds the person, hidden or not, and stays at 100 % with four times the ear
  noise.
- **Target smell** alone finds the person too, more slowly (196 steps against 125) and through
  more gas.
- **Hazard smell** cuts the gas dose by about 15 times for about 20 extra steps of detour.
- **Camera only fails**: past 1.2 m the cave is dark, the waving can no longer be seen, and the
  3 s memory runs out before the dog arrives. The robot has only the camera, so on the robot keep
  the room lit and the person in view. A microphone (the XIAO Sense has one) is the next step.

Every brain with every sense, person in open view:

| Brain | Reached | Mean steps |
|---|---|---|
| connectome (mirror-averaged) | 100 % | 141 |
| single brain | 100 % | 183 |
| without AOTU019 | 99 % | 301 |
| rewired (same cell types, shuffled) | 6 % | 431 |
| random network | 0 % | - |
| proportional / bang-bang / rule (no neurons) | 100 % | 141-142 |

The fly's wiring matters (shuffled and random circuits almost never get there; the unaveraged
brain and the one without AOTU019 are slower), and the connectome steers as well as the tuned
baselines, not better, as in fly-pursuit's and dog-follow's benchmarks.

Two fixes to the original simulator came with this: a dog sent to push a boulder it could not
yet reach stood still forever (it now creeps closer), and the range sensor now also sees a
boulder at the dog's flank (one was pushed there and pinned the dog).

## Measured on the robot, and not

2026-12-05: `flybrain-bittle probe --ble BittleC0_SSP` on our Bittle X (firmware B10_250717)
passed (identify, IMU, joints). Its yaw read +2314 degrees lying still, so the brain counts up its
own turn commands instead of using the IMU heading.

**Not yet run**: the camera firmware (compiles, not yet flashed), the camera path on real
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
