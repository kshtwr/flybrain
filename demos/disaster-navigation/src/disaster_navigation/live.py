"""Preview virtual vision and measured audio without issuing motor commands."""

from collections import deque
from math import isfinite, radians

from .sim import FINAL_COURSE, NavigationEnv

STALE_SECONDS = 0.5


def finite_number(value):
    return type(value) in (int, float) and abs(value) <= 1e9 and isfinite(value)


class LivePreview:
    """Inputs use course coordinates. Times are from the local receiver clock."""

    def __init__(self, seed=0):
        self.env = NavigationEnv(FINAL_COURSE, seed)
        self.pose = None
        self.audio = (0.0, 0.0)
        self.received = None
        self.path = deque(maxlen=400)

    def update(self, pose, left, right, now):
        if (
            not isinstance(pose, list | tuple)
            or len(pose) != 3
            or not all(finite_number(value) for value in pose)
        ):
            raise ValueError("Pose must be [x, y, heading_degrees] in course coordinates.")
        x, y, heading = pose
        if not (0 <= x < self.env.width and 0 <= y < self.env.height):
            raise ValueError("Pose is outside the course.")
        if not all(finite_number(value) and 0 <= value <= 1 for value in (left, right)):
            raise ValueError("Left and right audio levels must be numbers between 0 and 1.")
        self.pose = (x, y, radians(heading % 360))
        self.audio = (left, right)
        if self.received is not None and now - self.received >= STALE_SECONDS:
            self.path.clear()
        self.received = now
        if not self.path or self.path[-1] != (x, y):
            self.path.append((x, y))

    def snapshot(self, now):
        observation = None
        if self.received is None:
            state = "waiting"
        elif now - self.received >= STALE_SECONDS:
            state = "stale"
        elif not self.env.pose_clear(*self.pose[:2]):
            state = "wall_overlap"
        else:
            state = "ready"
            observation = {
                "ranges": self.env.ranges_at(*self.pose),
                "left": self.audio[0],
                "right": self.audio[1],
                "odor": 0.0,
                "hazard_odor": 0.0,
            }
        return {
            "live_status": state,
            "pose": self.pose,
            "observation": observation,
            "path": list(self.path),
        }
