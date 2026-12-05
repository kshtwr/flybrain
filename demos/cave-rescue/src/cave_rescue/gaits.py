"""From the brain's action (turn per tick, speed) to one of the Bittle's gaits.

| Action | Gait |
|---|---|
| retreat (speed < 0) | walk backward (`bkF`), sent at once |
| clear an obstacle (tool) | stand (`up`): no arm on our robot; with an arm, the claw goes here |
| turn faster than `spin` deg/s | turn in place (`vtL`, `vtR`) |
| turn faster than `curve` deg/s | walk in a curve (`wkL`, `wkR`) |
| slow (speed < 0.5) | crawl (`crF`) |
| otherwise | walk (`wkF`) |
"""

from __future__ import annotations

import math

from .brain import DT

# How fast each gait turns the robot, deg/s, + = left. ASSUMED, not measured on the robot (the
# same numbers as dog-follow's simulator): used to keep track of the robot's heading while the
# camera is down, so a remembered target stays put in the room as the robot turns.
TURN_RATE_DEG_S = {"vtL": 45.0, "vtR": -45.0, "wkL": 25.0, "wkR": -25.0}


def heading_step(gait: str, dt: float) -> float:
    """Radians the robot turns in ``dt`` seconds while running ``gait`` (+ = left)."""
    return math.radians(TURN_RATE_DEG_S.get(gait, 0.0)) * dt


URGENT = ("up", "bkF")  # stopping and backing away from a blast never wait
MIRROR = {"vtL": "vtR", "vtR": "vtL", "wkL": "wkR", "wkR": "wkL"}


def choose_gait(action: dict, spin: float = 60.0, curve: float = 25.0) -> str:
    if action["speed"] < 0:
        return "bkF"
    if action["tool"]:
        return "up"
    turn = math.degrees(action["turn"]) / DT  # deg/s, + = left
    if action["speed"] == 0 and abs(turn) < 1:
        return "up"
    if abs(turn) >= spin:
        return "vtL" if turn > 0 else "vtR"
    if abs(turn) >= curve:
        return "wkL" if turn > 0 else "wkR"
    return "crF" if action["speed"] < 0.5 else "wkF"


class Legs:
    """Sends a gait only when it changes and the last one has run ``min_gait_s`` (about one
    step cycle); stopping and retreating are sent at once. ``turn_sign=-1`` swaps left and
    right. ``bot=None`` (observe only): decides but sends nothing."""

    def __init__(self, bot, min_gait_s: float = 1.2, turn_sign: int = 1):
        self.bot, self.min_gait_s, self.turn_sign = bot, min_gait_s, turn_sign
        self.current = "up"  # as chosen (before any left/right swap)
        self.since = -1e9
        self.sent = 0

    def want(self, gait: str, now: float) -> bool:
        """Returns True if a command went out."""
        if gait == self.current:
            return False
        if gait not in URGENT and now - self.since < self.min_gait_s:
            return False
        skill = MIRROR.get(gait, gait) if self.turn_sign < 0 else gait
        if self.bot is not None:
            self.bot.skill(skill, wait=False)
        self.current, self.since = gait, now
        self.sent += 1
        return True


class LookAndTurn:
    """The real robot, searching. Its camera can only see waving while the dog stands still
    (walking moves the whole picture), so: stand and look for ``look_s``, then turn in place
    for ``turn_s`` toward the brain's sweep side, and again."""

    def __init__(self, look_s: float = 3.0, turn_s: float = 1.5):
        self.look_s, self.turn_s = look_s, turn_s
        self.start: float | None = None

    def reset(self) -> None:
        self.start = None

    def gait(self, now: float, scan_dir: int) -> str:
        if self.start is None:
            self.start = now
        phase = (now - self.start) % (self.look_s + self.turn_s)
        if phase < self.look_s:
            return "up"
        return "vtL" if scan_dir > 0 else "vtR"
