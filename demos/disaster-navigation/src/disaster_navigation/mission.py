"""Fixed-start camera and odor navigation, with a bounded Bittle motion adapter."""

from math import ceil, cos, degrees, hypot, radians, sin
from time import monotonic

from .live import STALE_SECONDS, finite_number
from .policy import choose_action, make_policy
from .sim import CAMERA_COURSE, MAX_STEPS, RADIUS, RESCUE_METERS_PER_CELL, NavigationEnv


def angle_delta(angle, reference):
    return (angle - reference + radians(180)) % radians(360) - radians(180)


class RescueMission:
    """Camera events carry a body-relative bearing, clockwise positive."""

    def __init__(self, factory, *, stride_m, clearance_m):
        if not all(finite_number(value) and value > 0 for value in (stride_m, clearance_m)):
            raise ValueError("Provide positive calibrated stride, clearance, and meters per cell.")
        if stride_m > 0.2 or clearance_m > 0.5:
            raise ValueError("Use a stride of at most 0.2 m and a clearance of at most 0.5 m.")
        self.factory = factory
        self.env = NavigationEnv(CAMERA_COURSE)
        self.stride = stride_m / RESCUE_METERS_PER_CELL
        self.clearance = max(RADIUS, clearance_m / RESCUE_METERS_PER_CELL)
        self.target_distance = 1 / RESCUE_METERS_PER_CELL
        self.reset()
        if not self.env.pose_clear(*self.pose[:2], self.clearance):
            raise ValueError("The calibrated clearance does not fit at the starting mark.")

    def reset(self):
        self.policy = make_policy(self.factory)
        self.state = "armed"
        self.detail = "Waiting for Help trigger."
        self.pose = (self.env.start[0] + 0.5, self.env.start[1] + 0.5, 0.0)
        self.target = None
        self.odors = {}
        self.bearing = None
        self.camera_time = None
        self.path = [self.pose[:2]]
        self.steps = self.blocked = 0
        self.action = None
        self.yaw_zero = None
        self.desired_heading = 0.0

    def camera(self, bearing, now):
        if bearing is not None and not (finite_number(bearing) and -180 <= bearing <= 180):
            raise ValueError("Camera bearing must be between -180 and 180 degrees or null.")
        self.bearing = bearing
        self.camera_time = now

    def trigger(self):
        if self.state != "armed":
            raise ValueError("The mission must be armed at the starting mark.")
        self.state = "acquiring"
        self.detail = "Help received. Waiting for a fresh target detection and heading."

    def halt(self, reason):
        self.state, self.detail = "stopped", reason

    def update_heading(self, yaw):
        # Bittle's normalized yaw is counterclockwise; the course's heading is clockwise.
        if self.yaw_zero is None:
            self.yaw_zero = yaw
        self.pose = (*self.pose[:2], radians((self.yaw_zero - yaw) % 360))

    def camera_fresh(self, now):
        return self.camera_time is not None and now - self.camera_time < STALE_SECONDS

    def acquire(self, now):
        if self.bearing is None or not self.camera_fresh(now) or self.yaw_zero is None:
            return
        x, y, heading = self.pose
        angle = heading + radians(self.bearing)
        target = (x + cos(angle) * self.target_distance, y + sin(angle) * self.target_distance)
        try:
            odors = self.env.anchor_odor(*target)
        except ValueError as exc:
            self.halt(f"Cannot anchor the one-meter target: {exc}")
            return
        self.odors = odors
        self.target = target
        self.state, self.detail = "running", "Navigating to the anchored target."
        self.desired_heading = heading

    def observe(self, now):
        x, y, heading = self.pose
        visible = self.bearing is not None and self.camera_fresh(now)
        return {
            "ranges": self.env.ranges_at(x, y, heading),
            "left": 0.0,
            "right": 0.0,
            "odor": self.env.odor_at(self.odors, x, y),
            "hazard_odor": 0.0,
            "target_visible": visible,
            "target_bearing_deg": self.bearing if visible else None,
        }

    def decide(self, now):
        if not self.camera_fresh(now):
            self.halt("Camera feed stale. Reset at the start mark.")
            return "wait"
        if self.steps >= MAX_STEPS:
            self.halt("Mission step limit reached. Reset at the start mark.")
            return "wait"
        action = choose_action(self.policy, self.observe(now))
        self.steps += 1
        self.action = action
        if action in ("forward", "reverse") and not self.clear_path(action):
            self.blocked += 1
            return "wait"
        return action

    def clear_path(self, action):
        x, y, heading = self.pose
        travel = self.stride if action == "forward" else -self.stride
        pieces = ceil(self.stride / min(self.clearance, 0.1))
        return all(
            self.env.pose_clear(
                x + travel * cos(heading) * step / pieces,
                y + travel * sin(heading) * step / pieces,
                self.clearance,
            )
            for step in range(pieces + 1)
        )

    def translated(self, action, initial_heading):
        travel = self.stride if action == "forward" else -self.stride
        x, y, heading = self.pose
        delta = angle_delta(heading, initial_heading)
        direction = initial_heading + delta / 2
        self.pose = (x + travel * cos(direction), y + travel * sin(direction), heading)
        self.path.append(self.pose[:2])
        if not self.env.pose_clear(*self.pose[:2], self.clearance):
            self.halt("Estimated footprint overlaps the virtual wall. Reset at the start mark.")
        elif (
            self.target
            and hypot(self.pose[0] - self.target[0], self.pose[1] - self.target[1]) < 0.5
        ):
            self.state, self.detail = "arrived", "Estimated pose reached the target area."

    def frame(self, now):
        frame = self.env.frame()
        frame.update(
            pose=self.pose,
            target=self.target,
            path=self.path.copy(),
            observation=self.observe(now),
            steps=self.steps,
            success=self.state == "arrived",
            mission_state=self.state,
            mission_detail=self.detail,
            blocked=self.blocked,
            action=self.action,
            heading_degrees=degrees(self.pose[2]),
        )
        return frame


def run_motion(bot, action, heading, *, walk_seconds, sample, turn_heading=None, clock=monotonic):
    """Send one bounded primitive. Always command stand when a gait was attempted."""
    gaits = {"forward": "wkF", "reverse": "bk", "left": "vtL", "right": "vtR"}
    turning = action in ("left", "right")
    turn_sign = 1 if action == "right" else -1
    target = heading + turn_sign * radians(15) if turn_heading is None else turn_heading
    duration = 1.5 if turning else walk_seconds
    initial = sample()
    if initial is None:
        raise RuntimeError("Motion interrupted or sensor feed stale.")
    if turning and angle_delta(initial, target) * turn_sign >= 0:
        return
    try:
        started = clock()
        if not bot.skill(gaits[action], timeout=0.8):
            raise RuntimeError("Bittle did not acknowledge the gait.")
        deadline = started + duration
        while True:
            angle = sample()
            if angle is None:
                raise RuntimeError("Motion interrupted or sensor feed stale.")
            delta = angle_delta(angle, heading)
            if not turning and abs(delta) > radians(10):
                raise RuntimeError("Measured yaw drifted during a straight motion.")
            if turning and angle_delta(angle, target) * turn_sign >= 0:
                break
            if clock() >= deadline:
                if turning:
                    raise RuntimeError("Bittle did not complete the turn in time.")
                break
    finally:
        if not bot.skill("up", timeout=0.8):
            raise RuntimeError("Bittle did not acknowledge stop.")
