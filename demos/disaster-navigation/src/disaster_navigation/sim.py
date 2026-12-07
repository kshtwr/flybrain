"""Deterministic 2D navigation environment with local sensor observations."""

from collections import deque
from importlib.resources import files
from math import atan2, cos, degrees, exp, floor, hypot, pi, sin
from random import Random

ACTIONS = ("wait", "forward", "reverse", "left", "right")
SENSORS = ("sight", "hearing", "smell", "hazard_smell")
RAY_ANGLES = (-60, -30, 0, 30, 60)
RANGE = 6
MAX_STEPS = 1800
RADIUS = 0.24
HAZARD_REACH = 7
TICK_SECONDS = 0.1
CALL_PERIOD_STEPS = 24
CALL_ACTIVE_STEPS = 4
FINAL_COURSE = "Final demo"
CAMERA_COURSE = "Camera rescue"
RESCUE_METERS_PER_CELL = 0.2
CAMERA_HALF_FOV = 30

# Walls (#), rubble (x), spawn (S), targets (T), and hazard sources (H).
FLOORS = {
    CAMERA_COURSE: (
        "############",
        "#....#.....#",
        "#.S..#.T...#",
        "#....#.....#",
        "#....#.....#",
        "#....#.....#",
        "#..........#",
        "#..........#",
        "#..........#",
        "############",
    ),
    FINAL_COURSE: (
        "##################",
        "#.......#.......T#",
        "#.......#........#",
        "#.S.....#.......T#",
        "#.......#........#",
        "#.......#.......T#",
        "#.......#........#",
        "#................#",
        "#................#",
        "##################",
    ),
    "Hazard detour": (
        "########################",
        "#......................#",
        "#.S........H.........T.#",
        "#...################...#",
        "#...################...#",
        "#...################...#",
        "#...################...#",
        "#...################...#",
        "#......................#",
        "#......................#",
        "########################",
    ),
    "Clinic": (
        "########################",
        "#.......#......#......T#",
        "#.......#..x...#.......#",
        "#.......#......#.......#",
        "#.......#..............#",
        "###..####..#############",
        "#......................#",
        "#..S......xx...........#",
        "#......................#",
        "#####..######..####..###",
        "#........#.......#.....#",
        "#....x...#.......#.....#",
        "#....................T.#",
        "########################",
    ),
    "Underground station": (
        "########################",
        "#S.......#............T#",
        "#........#..x..........#",
        "#..x.....#......#####..#",
        "#........#......#......#",
        "#........###..###......#",
        "###..#####.............#",
        "#.................x....#",
        "#.....##..##############",
        "#.....#................#",
        "#..x..#..xx............#",
        "#.................T....#",
        "########################",
    ),
    "Nav2 training arena": tuple(
        files(__package__)
        .joinpath("maps", "nav2_arena.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    ),
}


class NavigationEnv:
    """Pass only reset/step observations to the policy. Map and pose are for display."""

    def __init__(self, layout="Clinic", seed=0, *, floor=None):
        self.layout = layout
        self.floor = tuple(FLOORS[layout] if floor is None else floor)
        if (
            not self.floor
            or not self.floor[0]
            or any(len(row) != len(self.floor[0]) or set(row) - set("#x.STH") for row in self.floor)
        ):
            raise ValueError("Floor must be a rectangular grid of #, x, ., S, T and H.")
        self.width = len(self.floor[0])
        self.height = len(self.floor)
        starts = self._cells("S")
        self.targets = self._cells("T")
        self.hazards = self._cells("H")
        if len(starts) != 1 or not self.targets:
            raise ValueError("Floor needs one S and at least one T.")
        self.start = starts[0]
        if not set(self.targets).issubset(self._distances(self.start)):
            raise ValueError("Every target must be reachable from the starting cell.")
        self.base_floor = self.floor
        self.free_cells = self._cells(".")
        self.sensors = set(SENSORS)
        if self.layout == FINAL_COURSE:
            self.sensors.difference_update(("smell", "hazard_smell"))
        if self.layout == CAMERA_COURSE:
            self.sensors.difference_update(("hearing", "hazard_smell"))
        self.reset(seed)

    def _cells(self, marker):
        return [
            (x, y) for y, row in enumerate(self.floor) for x, c in enumerate(row) if c == marker
        ]

    def reset(self, seed=0):
        self.seed = seed
        rng = Random(seed)
        self.target = rng.choice(self.targets)
        self.floor = self.base_floor
        self.odor_distances = self._distances(self.target)
        # Keep designed hazard routes fixed for repeatable avoidance comparisons.
        rubble_count = (
            0
            if self.hazards or self.layout in (FINAL_COURSE, CAMERA_COURSE)
            else min(4, len(self.free_cells))
        )
        for x, y in rng.sample(self.free_cells, rubble_count):
            previous = self.floor
            row = self.floor[y]
            self.floor = (*self.floor[:y], row[:x] + "x" + row[x + 1 :], *self.floor[y + 1 :])
            distances = self._distances(self.target)
            if self.start in distances:
                self.odor_distances = distances
            else:
                self.floor = previous
        self.hazard_field = {}
        for source in self.hazards:
            for cell, distance in self._distances(source).items():
                if distance < HAZARD_REACH:
                    concentration = (1 - distance / HAZARD_REACH) ** 2
                    self.hazard_field[cell] = max(self.hazard_field.get(cell, 0), concentration)
        self.exposure = 0.0
        self.x, self.y = (coordinate + 0.5 for coordinate in self.start)
        self.heading = rng.choice((pi, pi / 6, -pi / 6, 0)) if self.layout == FINAL_COURSE else 0.0
        self.steps = self.collisions = 0
        self.success = False
        return self.observe()

    def _distances(self, origin):
        distances = {origin: 0}
        frontier = deque([origin])
        while frontier:
            x, y = frontier.popleft()
            for cell in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if cell not in distances and not self._solid(*cell):
                    distances[cell] = distances[x, y] + 1
                    frontier.append(cell)
        return distances

    def _solid(self, x, y):
        return not (0 <= x < self.width and 0 <= y < self.height) or self.floor[y][x] in "#x"

    def _hazard_level(self):
        return self.hazard_field.get((floor(self.x), floor(self.y)), 0.0)

    def pose_clear(self, x, y, radius=RADIUS):
        """Check the circular footprint in map units at a measured position."""
        for row in range(floor(y - radius), floor(y + radius) + 1):
            for col in range(floor(x - radius), floor(x + radius) + 1):
                if self._solid(col, row):
                    dx = max(col - x, x - col - 1, 0)
                    dy = max(row - y, y - row - 1, 0)
                    if hypot(dx, dy) < radius:
                        return False
        return True

    def _ray(self, x, y, angle):
        for i in range(1, RANGE * 10 + 1):
            distance = i / 10
            if self._solid(floor(x + cos(angle) * distance), floor(y + sin(angle) * distance)):
                return distance
        return RANGE

    def ranges_at(self, x, y, heading):
        """Cast the training sensor rays from any map pose, with heading in radians."""
        return [self._ray(x, y, heading + angle * pi / 180) for angle in RAY_ANGLES]

    def odor_at(self, distances, x, y):
        return exp(-distances.get((floor(x), floor(y)), float("inf")) / 12)

    def anchor_odor(self, x, y):
        cell = (floor(x), floor(y))
        distances = self._distances(cell) if not self._solid(*cell) else {}
        if self.start not in distances:
            raise ValueError("The target must be on reachable floor.")
        return distances

    def observe(self):
        tx, ty = (coordinate + 0.5 for coordinate in self.target)
        dx, dy = tx - self.x, ty - self.y
        distance = hypot(dx, dy)
        left = right = 0.0
        if "hearing" in self.sensors and self.steps % CALL_PERIOD_STEPS < CALL_ACTIVE_STEPS:
            attenuation = 1.0
            # In the final demo, the real speaker is on an open floor.
            if self.layout != FINAL_COURSE:
                samples = max(1, int(distance * 10))
                crossed = {
                    (int(self.x + dx * i / samples), int(self.y + dy * i / samples))
                    for i in range(1, samples)
                }
                attenuation = 0.72 ** sum(self._solid(*cell) for cell in crossed)
            level = attenuation / (1 + distance * 0.16)
            pan = (dy * cos(self.heading) - dx * sin(self.heading)) / max(distance, 0.01)
            left, right = level * (1 - pan) / 2, level * (1 + pan) / 2
        observation = {
            "ranges": self.ranges_at(self.x, self.y, self.heading)
            if "sight" in self.sensors
            else None,
            "left": left,
            "right": right,
            "odor": self.odor_at(self.odor_distances, self.x, self.y)
            if "smell" in self.sensors
            else 0.0,
            "hazard_odor": self._hazard_level() if "hazard_smell" in self.sensors else 0.0,
        }
        if self.layout == CAMERA_COURSE:
            bearing = (degrees(atan2(dy, dx) - self.heading) + 180) % 360 - 180
            dropout = self.seed != 0 and (self.steps + self.seed * 7) % 53 >= 45
            visible = abs(bearing) <= CAMERA_HALF_FOV and not dropout
            observation["target_visible"] = visible
            observation["target_bearing_deg"] = bearing if visible else None
        return observation

    def step(self, action):
        """Advance one tick and return observation, reward, terminated, truncated, info."""
        if action not in ACTIONS:
            raise ValueError(f"Unknown action: {action}")
        if self.success or self.steps >= MAX_STEPS:
            raise ValueError("Reset before starting another episode.")
        self.steps += 1
        reward = -0.01
        if action in ("left", "right"):
            self.heading = (self.heading + (-1 if action == "left" else 1) * pi / 12) % (2 * pi)
        elif action in ("forward", "reverse"):
            stride = 0.18 if action == "forward" else -0.18
            x = self.x + cos(self.heading) * stride
            y = self.y + sin(self.heading) * stride
            if self.pose_clear(x, y):
                self.x, self.y = x, y
            else:
                self.collisions += 1
                reward -= 0.2
        dose = self._hazard_level() * TICK_SECONDS
        self.exposure += dose
        reward -= 2 * dose
        self.success = hypot(self.x - self.target[0] - 0.5, self.y - self.target[1] - 0.5) < 0.5
        if self.success:
            reward += 10
        truncated = self.steps >= MAX_STEPS and not self.success
        return (
            self.observe(),
            reward,
            self.success,
            truncated,
            {
                "collisions": self.collisions,
                "hazard_exposure": self.exposure,
            },
        )

    def frame(self):
        return {
            "layout": self.layout,
            "floor": [row.translate(str.maketrans("STH", "...")) for row in self.floor],
            "hazard_field": [[*cell, level] for cell, level in self.hazard_field.items()],
            "target": self.target,
            "pose": [self.x, self.y, self.heading],
            "seed": self.seed,
            "steps": self.steps,
            "call_index": self.steps // CALL_PERIOD_STEPS,
            "seconds": self.steps * TICK_SECONDS,
            "collisions": self.collisions,
            "hazard_exposure": self.exposure,
            "success": self.success,
            "expired": self.steps >= MAX_STEPS and not self.success,
            "sensors": sorted(self.sensors),
            "observation": self.observe(),
        }
