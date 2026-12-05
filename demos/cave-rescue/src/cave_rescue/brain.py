"""The brain: fuse cues, then approach / retreat from a blast / clear an obstacle / search.

The decision logic is plain code. The STEERING toward the person is the fly's small-object
pursuit circuit (LC10a -> AOTU019 / AOTU025 -> DNa02, 265 neurons from FlyWire; see
``flybrain_models.pursuit``): the fused bearing goes in as the target's azimuth, the
left-right DNa02 difference comes out as a turn rate. Its variants (rewired, random, without
AOTU019, one unaveraged brain) and three brains with no neurons can stand in for it, so you can
check whether the wiring matters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

from .perception import Trend, obstacle_cue, wrap

DT = 0.1  # seconds per decision (10 a second)
MAX_TURN_TICK = 0.3  # rad per decision, the most one tick may turn (~170 deg/s)

BRAINS = (
    "connectome",
    "single-brain",
    "no-aotu019",
    "rewired",
    "random",
    "proportional",
    "bang-bang",
    "rule",
)


class RuleSteer:
    """The original cave_rescue.py steering: turn = 2 x bearing per tick, capped. No neurons."""

    def reset(self) -> None:
        pass

    def step(self, azimuth, dt, arousal=1.0):
        from flybrain_models.pursuit import PursuitOutput

        tick = 0.0 if azimuth is None else max(-MAX_TURN_TICK, min(MAX_TURN_TICK, 2.0 * azimuth))
        return PursuitOutput(tick / DT, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def make_steer(name: str):
    from flybrain_models.pursuit import BangBangSteer, ProportionalSteer, PursuitCircuit

    makers = {
        "connectome": PursuitCircuit.from_pack,
        "single-brain": lambda: PursuitCircuit.from_pack(mirror_average=False),
        "no-aotu019": lambda: PursuitCircuit.from_pack(ablate=("AOTU019",)),
        "rewired": lambda: PursuitCircuit.from_pack(variant="rewired"),
        "random": lambda: PursuitCircuit.from_pack(variant="random"),
        "proportional": ProportionalSteer,
        "bang-bang": BangBangSteer,
        "rule": RuleSteer,
    }
    if name not in makers:
        raise ValueError(f"unknown brain {name!r}; choose from {', '.join(BRAINS)}")
    return makers[name]()


@dataclass
class Senses:
    cues: list = field(default_factory=list)
    light: str = "bright"
    sound_level: str = "quiet"
    blast: bool = False
    range_cm: float | None = None
    obstacle_small: bool = True
    odor: tuple[float, float] | None = None  # target smell 0..1 at (left, right) antenna
    hazard: tuple[float, float] | None = None  # hazard smell 0..1 at (left, right) antenna
    blind: bool = False  # the camera is down (no pictures), not merely seeing nothing


SENSES = ("wave", "help", "warm", "smell", "hazard")  # waving, hearing, heat, two smells


class Brain:
    # "see": the target found by name in the camera picture (objects.py, robot only)
    WEIGHTS: ClassVar[dict[str, float]] = {"help": 1.0, "wave": 1.0, "warm": 1.2, "see": 1.2}
    MODES: ClassVar[dict[str, set[str]]] = {
        "full": set(SENSES),
        "full-no-hazard": set(SENSES) - {"hazard"},
        "vision": {"wave", "see"},
        "object": {"see"},  # only the target found by name (--target): no wave detector
        "hearing": {"help"},
        "thermal": {"warm"},
        "smell": {"smell"},
        "vision+hearing": {"wave", "see", "help"},
        "hearing+smell": {"help", "smell", "hazard"},
    }
    MEMORY_TICKS = 30  # a target out of view is remembered this long (3 s)
    BLIND_TICKS = 80  # with the camera down, keep going to where it was this long (8 s)
    HAZARD_BACK = 0.6  # hazard smell this strong: back out
    HAZARD_TURN = 0.03  # this strong: bend the path away from the stronger side
    DETOUR_STEP, DETOUR_MAX = 0.12, 1.6  # rad added per tick, and at most
    DETOUR_DECAY = 0.97  # per tick in clear air

    def __init__(self, mode: str = "full", tools: bool = True, steer: str = "connectome"):
        if mode not in self.MODES:
            raise ValueError(f"unknown senses {mode!r}; choose from {', '.join(self.MODES)}")
        self.use, self.tools = self.MODES[mode], tools
        self.steer_name = steer
        self.steerer = make_steer(steer)
        self.freeze, self.mem, self.hd, self.scan_dir, self.t = 0, None, 0.0, 1, 0
        self.last_out = None  # the circuit's last output (DNa02 rates etc.), for the dashboard
        self.state = "search"
        self.odor_trend = Trend()
        self.detour = 0.0  # rad added to the target's bearing to go around a hazard
        self.casting = 0  # ticks left of a turn while sniffing

    def steer(self, bearing: float | None) -> float:
        """Turn per tick (rad) toward ``bearing`` (rad, + = left), from the pursuit circuit."""
        out = self.steerer.step(bearing, DT)
        self.last_out = out
        return max(-MAX_TURN_TICK, min(MAX_TURN_TICK, out.turn * DT))

    def _hazard(self, s: Senses) -> bool:
        """Update the detour from the hazard smell; True if the dog must back out now.

        Two antennae say which side the gas is stronger on: while there is gas, bend the path
        further away from that side; once the air is clear, slowly straighten out."""
        if "hazard" not in self.use or s.hazard is None:
            return False
        left, right = s.hazard
        level = (left + right) / 2
        if level >= self.HAZARD_TURN:
            away = 1 if right > left else -1  # gas stronger on the right: bend left (+)
            d = self.detour + away * self.DETOUR_STEP
            self.detour = max(-self.DETOUR_MAX, min(self.DETOUR_MAX, d))
        elif level < self.HAZARD_TURN / 2:
            self.detour *= self.DETOUR_DECAY
        return level >= self.HAZARD_BACK

    def decide(self, s: Senses, heading: float | None = None) -> dict:
        """Returns dict: turn (rad/tick), speed (-1..1), tool (None|'grab'|'push'), lamp (bool).

        ``heading`` (rad, + = left) is the robot's own compass reading if it has one; without
        it the brain counts up its own turn commands."""
        self.t += 1
        if heading is not None:
            self.hd = heading
        a = {"turn": 0.0, "speed": 0.0, "tool": None, "lamp": s.light == "dark"}
        if s.blast and self.freeze == 0:  # NEGATIVE stimulus: back away
            self.freeze = 8
        if self._hazard(s) and self.freeze == 0:  # too much gas: back out, then go around
            self.freeze = 4
        if self.freeze > 0:
            self.freeze -= 1
            a["speed"] = -0.8
            self.steer(None)  # the circuit keeps running, with no target
            self.state = "retreat"
            return a
        # ---- fuse the cues into one bearing (confidence-weighted average of directions)
        sx = sy = tot = 0.0
        for c in s.cues:
            if c.kind in self.use:
                w = self.WEIGHTS[c.kind] * c.conf
                sx, sy, tot = sx + w * math.cos(c.bearing), sy + w * math.sin(c.bearing), tot + w
        if tot > 0.15:  # remember the target in the dog's own compass frame
            self.mem = (self.hd + math.atan2(sy, sx), self.t)  # so it survives pauses
        keep = self.BLIND_TICKS if s.blind else self.MEMORY_TICKS
        have = self.mem is not None and self.t - self.mem[1] < keep
        # ---- blocked path: clear it with the claw (small) or shove it with the head (big)
        if obstacle_cue(s.range_cm):
            a["tool"] = "grab" if (self.tools and s.obstacle_small) else "push"
            self.steer(None)
            self.state = "clear"
            return a
        odor = s.odor if "smell" in self.use else None
        level = None if odor is None else (odor[0] + odor[1]) / 2
        change = None if level is None else self.odor_trend.add(level)
        if have:
            bearing = wrap(self.mem[0] - self.hd + self.detour)
            a["turn"] = self.steer(bearing)
            near = abs(bearing) < 0.35
            a["speed"] = (1.0 if near else 0.3) * (0.7 if s.sound_level == "loud" else 1.0)
            self.state = "detour" if abs(self.detour) > 0.2 else "approach"
        elif level is not None and level > 0.01:  # sniff: toward the stronger antenna
            self.steer(None)
            if self.casting > 0:  # it got weaker: turning round
                self.casting -= 1
                a["turn"], a["speed"] = 0.25 * self.scan_dir, 0.1
            elif change is not None and change < 0:
                self.casting = 6
                self.odor_trend.reset()
            else:
                side = (odor[0] - odor[1]) / (odor[0] + odor[1])  # + = stronger on the left
                turn = max(-0.25, min(0.25, 10 * side)) + 0.1 * self.detour
                a["turn"], a["speed"] = turn, 0.8
            self.state = "sniff"
        else:  # nothing known: sweep and creep
            self.steer(None)
            if self.t % 40 == 0:
                self.scan_dir *= -1
            a["turn"], a["speed"] = 0.15 * self.scan_dir, 0.25
            self.state = "search"
        if heading is None:
            self.hd += a["turn"]
        return a

    def target_bearing(self) -> float | None:
        """Where the remembered target is now, relative to the robot (rad), or None."""
        if self.mem is None or self.t - self.mem[1] >= 30:
            return None
        return wrap(self.mem[0] - self.hd)
