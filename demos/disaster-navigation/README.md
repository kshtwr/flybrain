# Disaster navigation

Play a top-down rescue course in Flydeck. The robot can detect obstacles with five
range rays, listen for an intermittent stereo beacon, and follow a simulated odor
signal. The goal is to get close enough to locate the source.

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

## Courses and sensor models

Clinic and Underground station are original courses. Nav2 training arena adapts the
[ROS Navigation2 TurtleBot3 occupancy map](https://github.com/ros-navigation/navigation2/blob/humble/nav2_bringup/maps/turtlebot3_world.pgm).
The map was cropped to known free space, downsampled, thresholded, and given a
closed boundary, start, targets, and rubble. See the [map license](src/disaster_navigation/maps/LICENSE-Nav2.txt).

The robot has a circular collision footprint. Sound attenuates with distance and
occupied cells along the path and is panned according to robot heading. The odor
reading falls off with traversable distance to the source. It therefore follows
open passages. These are simplified sensor models for navigation experiments.

To bring in another floor plan, convert the walls and doors into a rectangular
text grid with `#` for walls, `x` for rubble, `.` for clear space, one `S` for
the start, and one or more reachable `T` cells for possible targets. Then run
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
levels), and `odor` (concentration). Use `env.sensors.discard("smell")` to disable
a sensor for an ablation. Disabled sight returns `None` and disabled audio or
odor returns zero. Episodes end on a successful search or after 1,800 steps.
