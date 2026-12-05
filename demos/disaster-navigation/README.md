# Disaster navigation

Play a top-down rescue course in Flydeck. The robot can detect obstacles with five
range rays, listen for an intermittent stereo call for help, follow a target odor, and
avoid a separate hazard odor. The goal is to locate the target with low exposure.

## Play in Flydeck

Run `uv sync` from the repository. On Windows, start or restart `uv run flydeck`.
In the packaged Mac app, select **Use my flybrain folder…**, choose this checkout,
and press **Reload list**. Select **Disaster navigation**, tick **Try in simulator**,
then press **Start**.

Drive with the arrow keys or on-screen buttons. Click **Enable speaker audio**
to hear the target say “Help!” from the robot's perspective. The left and right meters show the readings passed to the
policy. Toggle any sensor and reuse the same course and seed to compare runs.
Change the seed and select **Reset course** to vary rubble and the target location.
The simulator runs offline after the Python workspace is installed.

**Hazard detour** starts with a short route straight ahead through the plume
and a longer route below the wall. Turn on **Show hazard plume** to see where it
spreads. Compare time, collisions, and hazard exposure after taking each route.
Turning off **Hazard smell** hides its sensor reading while exposure still counts.
Hazard courses keep the rubble layout fixed so you can repeat those comparisons.

## Courses and sensor models

### Camera rescue on the Bittle

**Camera rescue** uses tape marks for a fixed start and a fixed target exactly
one meter ahead. One cell represents 0.20 m. On the default floor, put the
robot at `(2.5, 2.5)` facing right and the object at `(7.5, 2.5)`. Leave room
below the imaginary wall for the detour. No overhead camera is required:
the laptop estimates position from acknowledged, measured-length walk bursts
and Bittle IMU yaw. This estimate can drift, so verify it against floor marks
after a forward, turn, forward sequence before using the full route.

1. Start with **Disaster navigation** in simulator mode and select **Camera
   rescue**. The target is visible in the synthetic 60° camera field even
   through the virtual wall. Nonzero seeds add deterministic camera dropouts.
   The policy sees only camera visibility and bearing, local simulated odor,
   and the existing five range rays. Audio is a start event on hardware.
2. For the robot, have the hardware team build the updated
   [Fly Pursuit firmware](../../firmware/bittle/fly_pursuit/README.md#camera-rescue)
   for the actual board, with voice enabled. In Flydeck choose the robot and
   **Camera rescue (robot)**. Leave **Laptop policy** empty to use the onboard
   rescue policy. A Python `module:factory` can be supplied for comparison.
3. Measure a short straight walk burst on the demo floor, including the
   distance it covers while settling after stop. Enter **Walk command duration**
   and the measured **Stride**. The training environment uses 3.6 cm per
   action, so aim for a burst close to that. Enter a **Clearance radius**
   measured from the robot center to cover the body, paws, overshoot, and
   tracking error. Test the
   yaw sign on your firmware and center the camera while driving.
4. Teach the spoken Help phrase in **custom voice slot 6** before arming the
   rescue firmware. Use **Trigger Help** for the first run, then test the
   voice trigger. The robot waits for a fresh target detection and heading, anchors
   the odor source one meter along the observed bearing, then runs. An explicit
   no-target frame keeps odor available. Missing camera or IMU messages halt
   motion. After a stop, physically return the robot to the start mark before
   pressing **Re-arm at start mark**.

The default camera adapter reuses Fly Pursuit's Bluetooth/USB `@FP` result
reader. A result such as `@FP 300 -30 5 69 76 80;` contains the centered
bounding box and score. `@FP 301 -;` means no target. The adapter uses the
camera bearing with positive angles to the robot's right. Pose and detections
use the same Bittle connection. The stock camera
stream, which can skip unchanged detections, is unsuitable for the heartbeat
check. If the hardware team has a different detector or transport, select
**Receive camera detections from local bridge** and post to the robot
dashboard's local `/api/command` endpoint:

```json
{"action":"target_detection","bearing_deg":-12.5}
```

Send `bearing_deg: null` for every frame without the selected target. Use
the actual dashboard URL, `Content-Type: application/json`, and fresh frames.
A bridge can also submit `{"action":"help"}`. If using an existing firmware
build with a custom serial text reply for Help, enter that exact line in
**Voice Help serial token**. The onboard build supplies `@FR help;` directly.

Compare the shared reference policies with:

```powershell
uv run disaster-navigation --evaluate --layout "Camera rescue" --policy disaster_navigation.rescue_policy:connectome --seeds 0 1 2
uv run disaster-navigation --evaluate --layout "Camera rescue" --policy disaster_navigation.rescue_policy:proportional --seeds 0 1 2
```

Both references use the same wall-detour logic. The first uses the exported
fly circuit for camera steering and the second uses a proportional turn.
The laptop still owns virtual sensing, estimated pose, and the movement
clearance check when inference runs on the Bittle. This is a reference
controller for the course; the training team can test their own Python policy
and port its decision step before using it on the board.

### Final demo

**Final demo** has one virtual wall between the start and a caller. The only
route around the wall is along the bottom of the map. The geometry is fixed
and seeds vary the starting heading and caller location. Seed 0 starts at
`(2.5, 3.5)` facing right, with the speaker at `(16.5, 3.5)`. Both smell
channels default to zero. The virtual wall affects the sight rays and collision
checks, while audio travels through it to match an open physical floor.

Select **Final demo** in the simulated dashboard for manual or policy playback.
For repeatable training-team evaluation, run:

```powershell
uv run disaster-navigation --evaluate --layout "Final demo" --policy team_policy:make_policy --seeds 0 1 2 3
```

Repeat with `--disable-sensor hearing` to measure what the call contributes.
Use `NavigationEnv("Final demo")` for headless training with the same inputs.
The bundled example checks the interface and can time out at the wall. It
does not implement a detour strategy.

### Live pose and audio preview

In Flydeck, select **Disaster navigation**, check **Try in simulator** and
**Live demo preview**, leave **Policy factory** blank, and start. The preview
draws the measured path and virtual ranges and displays the measured audio
levels. It has no motor output. The camera calibration, microphone processing,
and physical action loop are separate parts of the final integration.

For a fixed URL while developing the adapter, start the same dashboard with:

```powershell
uv run disaster-navigation --live-preview --http-port 8768
```

The tracking and audio bridge sends **combined** samples to the dashboard's
local `POST /api/command` endpoint. Calibrate physical positions into map
units first. The origin is at the upper left, x increases to the right, and
y increases downward. Heading is in clockwise degrees from right. Use the
robot body's heading and local left/right audio levels normalized to 0–1.
Send both audio levels as zero between calls. At seed 0, align the real speaker
with map position `(16.5, 3.5)`.

```json
{"action":"live_sample","pose":[7.5,3.5,0],"left":0.2,"right":0.7}
```

Try a sample without the camera or mic:

```powershell
$sample = '{"action":"live_sample","pose":[7.5,3.5,0],"left":0.2,"right":0.7}'
1..20 | ForEach-Object {
    Invoke-RestMethod http://127.0.0.1:8768/api/command -Method Post -ContentType 'application/json' -Body $sample
    Start-Sleep -Milliseconds 100
}
```

The response includes `live_status` and the same observation fields used for
training. The straight-ahead ray in the sample above is 0.5 cells. When the feed
has been silent for 0.5 seconds or the measured footprint overlaps a virtual
wall, the dashboard publishes a null observation. The last pose stays visible
for diagnosis. Use `GET /api/state` or `/api/stream` to see tracking status. This
preview checks the current simulated footprint; the physical action runner
still needs its own motion clearance and stopping checks.

### Other courses

Clinic and Underground station are original courses. Nav2 training arena adapts the
[ROS Navigation2 TurtleBot3 occupancy map](https://github.com/ros-navigation/navigation2/blob/humble/nav2_bringup/maps/turtlebot3_world.pgm).
The map was cropped to known free space, downsampled, thresholded, and given a
closed boundary, start, targets, and rubble. See the [map license](src/disaster_navigation/maps/LICENSE-Nav2.txt).

The robot has a circular collision footprint. Sound attenuates with distance and
occupied cells along the path and is panned according to robot heading. The
target calls for 0.4 simulated seconds every 2.4 seconds. The policy receives
the left and right levels; speech recognition is outside this sensor model.
The bundled English “Help!” clip was synthesized with
[meSpeak](https://www.masswerk.at/mespeak/) and trimmed to 0.4 seconds. The odor
readings fall off with traversable distance to their sources, so they follow
open passages. Hazard odor has a shorter range. Its concentration is integrated
over time as exposure, and each increment reduces the training reward. These
are simplified sensor models for navigation experiments.

To bring in another floor plan, convert the walls and doors into a rectangular
text grid with `#` for walls, `x` for rubble, `.` for clear space, one `S` for
the start, one or more reachable `T` cells for targets, and optional `H` cells for
hazard sources. Then run
`uv run disaster-navigation --mock --floor your-floor.txt` and select **Imported floor**.

## Give the training team a policy entry point

From this checkout, run `uv sync --locked`. Put your controller in a Python
module importable by this environment. For a quick handoff, save the following
as `team_policy.py` in the repository root and run Flydeck or the evaluator from
that root:

```python
def make_policy():
    # Create fresh model state here. This factory runs once per episode.
    def act(observation):
        ranges = observation["ranges"]
        if ranges is not None and ranges[2] < 0.7:
            return "right"
        return "forward"

    return act
```

Run the same course and seeds for each candidate. Keep separate layouts or
seeds for final testing. **Hazard detour** has fixed geometry, so different
seeds on that course are repeats of the same scenario. The evaluator prints JSON
with per-episode success, timeout, steps, time, collisions, exposure, and reward.
Omit `--layout` to run all courses, omit `--policy` to run the bundled example, or
repeat `--disable-sensor` for sensor ablations.

```powershell
uv run disaster-navigation --evaluate --policy team_policy:make_policy --layout "Hazard detour" --seeds 0 1 2
uv run disaster-navigation --evaluate --policy team_policy:make_policy --layout "Hazard detour" --seeds 0 1 2 --disable-sensor hazard_smell
```

To watch the same policy in Flydeck, enter `team_policy:make_policy` in the
**Policy factory** field before starting, then click **Run policy** or **Step
policy** in the dashboard. Start with
`disaster_navigation.policy:example_policy` to check the connection without
having a trained model yet. Resetting creates a new policy instance. The
factory and policy run locally as Python code from your team.

## Train with the Python environment

`NavigationEnv` is the same simulation used by the dashboard. It can run
without a browser or wall-clock delays. Only pass the observation to the policy.
The dashboard frame includes the map, pose, and target for debugging.

```python
from disaster_navigation.sim import NavigationEnv

env = NavigationEnv("Clinic")
observation = env.reset(seed=4)
observation, reward, terminated, truncated, info = env.step("forward")
```

Import `ACTIONS`, `RAY_ANGLES`, `RANGE`, and `TICK_SECONDS` from
`disaster_navigation.sim` for the shared conventions. Actions are `wait`,
`forward`, `reverse`, `left`, and `right`. Each step represents 0.1 simulated
seconds. Movement advances 0.18 grid cells per step and turns rotate 15°.

| Observation key | Value |
| --- | --- |
| `ranges` | Distances in grid cells at −60°, −30°, 0°, +30°, +60° relative to the robot's heading. Positive angles point right. Maximum distance is 6 cells. |
| `left`, `right` | Normalized audio levels from 0 to 1. Both are zero between calls. |
| `odor` | Target concentration from 0 to 1. |
| `hazard_odor` | Hazard concentration from 0 to 1. |

Use `env.sensors.discard("smell")` or `env.sensors.discard("hazard_smell")` to
disable either odor channel independently. Disabled sight returns `None` and
disabled audio or odor returns zero. `info["hazard_exposure"]` is cumulative
exposure in simulated concentration-seconds. Episodes end on a successful
search or after 1,800 steps.
