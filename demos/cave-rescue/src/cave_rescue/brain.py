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

from .perception import obstacle_cue, wrap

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


class Brain:
    WEIGHTS: ClassVar[dict[str, float]] = {"help": 1.0, "wave": 1.0, "warm": 1.2}
    MODES: ClassVar[dict[str, set[str]]] = {
        "full": {"help", "wave", "warm"},
        "vision": {"wave"},
        "audio": {"help"},
        "thermal": {"warm"},
        "vision+audio": {"wave", "help"},
    }

    def __init__(self, mode: str = "full", tools: bool = True, steer: str = "connectome"):
        if mode not in self.MODES:
            raise ValueError(f"unknown senses {mode!r}; choose from {', '.join(self.MODES)}")
        self.use, self.tools = self.MODES[mode], tools
        self.steer_name = steer
        self.steerer = make_steer(steer)
        self.freeze, self.mem, self.hd, self.scan_dir, self.t = 0, None, 0.0, 1, 0
        self.last_out = None  # the circuit's last output (DNa02 rates etc.), for the dashboard
        self.state = "search"

    def steer(self, bearing: float | None) -> float:
        """Turn per tick (rad) toward ``bearing`` (rad, + = left), from the pursuit circuit."""
        out = self.steerer.step(bearing, DT)
        self.last_out = out
        return max(-MAX_TURN_TICK, min(MAX_TURN_TICK, out.turn * DT))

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
        have = self.mem is not None and self.t - self.mem[1] < 30
        # ---- blocked path: clear it with the claw (small) or shove it with the head (big)
        if obstacle_cue(s.range_cm):
            a["tool"] = "grab" if (self.tools and s.obstacle_small) else "push"
            self.steer(None)
            self.state = "clear"
            return a
        if have:
            bearing = wrap(self.mem[0] - self.hd)
            a["turn"] = self.steer(bearing)
            near = abs(bearing) < 0.35
            a["speed"] = (1.0 if near else 0.3) * (0.7 if s.sound_level == "loud" else 1.0)
            self.state = "approach"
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
