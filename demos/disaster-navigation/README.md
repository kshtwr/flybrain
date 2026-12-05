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
