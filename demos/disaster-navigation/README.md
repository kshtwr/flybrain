# Disaster navigation

Play a top-down rescue course in Flydeck. The robot can detect obstacles with five
range rays, listen for an intermittent stereo beacon, follow a target odor, and
avoid a separate hazard odor. The goal is to locate the target with low exposure.

## Play in Flydeck

Run `uv sync` from the repository. On Windows, start or restart `uv run flydeck`.
In the packaged Mac app, select **Use my flybrain folder…**, choose this checkout,
and press **Reload list**. Select **Disaster navigation**, tick **Try in simulator**,
then press **Start**.

Drive with the arrow keys or on-screen buttons. Click **Enable speaker audio**
to hear the beacon. The left and right meters show the readings passed to the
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
occupied cells along the path and is panned according to robot heading. The odor
readings fall off with traversable distance to their sources, so they follow
open passages. Hazard odor has a shorter range. Its concentration is integrated
over time as exposure, and each increment reduces the training reward. These
are simplified sensor models for navigation experiments.

To bring in another floor plan, convert the walls and doors into a rectangular
text grid with `#` for walls, `x` for rubble, `.` for clear space, one `S` for
the start, one or more reachable `T` cells for targets, and optional `H` cells for
hazard sources. Then run
`uv run disaster-navigation --mock --floor your-floor.txt` and select **Imported floor**.

## Train a policy

`NavigationEnv` is the same simulation used by the dashboard. It can run
without a browser or wall-clock delays. Only pass the observation to the policy.
The dashboard frame includes the map, pose, and target for debugging.

```python
from disaster_navigation.sim import NavigationEnv

env = NavigationEnv("Clinic")
observation = env.reset(seed=4)
observation, reward, terminated, truncated, info = env.step("forward")
```

Actions are `wait`, `forward`, `reverse`, `left`, and `right`. Observation
fields are `ranges` (five distances in grid cells), `left` and `right` (audio
levels), `odor` (target concentration), and `hazard_odor` (hazard concentration).
Use `env.sensors.discard("smell")` or `env.sensors.discard("hazard_smell")` to
disable either odor channel independently. Disabled sight returns `None` and
disabled audio or odor returns zero. `info["hazard_exposure"]` is cumulative
exposure in simulated concentration-seconds. Episodes end on a successful
search or after 1,800 steps.
