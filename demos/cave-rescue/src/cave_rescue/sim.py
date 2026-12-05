"""The simulated cave: tests the decision logic and the steering, not the real world.

A 4 m x 3 m cave. The robot starts at (0, 0) facing +x. A person (warm, calling, waving) is
about 3 m away behind two boulders. Past x = 1.2 m it is dark. A blast goes off at step 60.
Vision needs line of sight and light; thermal needs line of sight; sound goes around rocks.
Its numbers describe the simulator.
"""

from __future__ import annotations

import math
import random

import numpy as np

from .brain import Brain, Senses
from .perception import Cue, wrap


class Cave:
    STEP, MAXT, BLAST_T = 0.03, 500, 60  # metres per tick at full speed; ticks; blast tick

    def __init__(self, seed: int, audio_sigma: float = 0.35, hidden: bool = True):
        r = self.r = random.Random(seed)
        self.seed = seed
        self.person = (r.uniform(3.0, 3.6), r.uniform(-0.6, 0.6))
        self.dark_x, self.sigma = 1.2, audio_sigma
        off = 0.0 if hidden else 0.7  # hidden=False: boulders beside the path, not on it
        self.obst = [
            {
                "x": self.person[0] * t + r.uniform(-0.05, 0.05),
                "y": self.person[1] * t + r.uniform(-0.05, 0.05) + off,
                "r": 0.12,
                "small": r.random() < 0.5,
            }
            for t in (0.35, 0.65)
        ]
        self.x = self.y = self.th = 0.0
        self.t, self.busy, self.pend, self.lamp = 0, 0, None, False
        self.cleared, self.bumps = 0, 0

    def _dist(self) -> float:
        return math.hypot(self.person[0] - self.x, self.person[1] - self.y)

    def _los(self) -> bool:
        px, py = self.person
        dx, dy = px - self.x, py - self.y
        L2 = dx * dx + dy * dy
        for o in self.obst:
            u = max(0, min(1, ((o["x"] - self.x) * dx + (o["y"] - self.y) * dy) / L2))
            if math.hypot(o["x"] - (self.x + u * dx), o["y"] - (self.y + u * dy)) < o["r"]:
                return False
        return True

    def senses(self) -> Senses:
        g = self.r.gauss
        dist = self._dist()
        ang = wrap(math.atan2(self.person[1] - self.y, self.person[0] - self.x) - self.th)
        in_fov, los = abs(ang) < math.radians(30), self._los()
        light = "bright" if self.x < self.dark_x else "dark"
        cues = []
        lit = light == "bright" or (self.lamp and dist < 1.0)
        if los and lit and dist < 4 and in_fov and (self.t // 15) % 2 == 0:  # waving
            cues.append(Cue("wave", ang + g(0, 0.05), 0.9))
        if los and dist < 3.0 and in_fov:  # body heat
            cues.append(Cue("warm", ang + g(0, 0.08), min(1.0, 1.4 - dist / 3)))
        calling = (self.t % 24) < 8
        conf = min(1.0, 1.5 / (1 + dist))
        if calling and conf > 0.25:  # "help"
            cues.append(Cue("help", ang + g(0, self.sigma), conf))
        blast = self.t == self.BLAST_T
        level = "very_loud" if blast else "talking" if calling else "quiet"
        rng_cm, small = None, True  # range sensor
        for o in self.obst:  # "will my body hit this if I keep walking straight?"
            dx, dy = o["x"] - self.x, o["y"] - self.y
            ahead = dx * math.cos(self.th) + dy * math.sin(self.th)
            side = abs(-dx * math.sin(self.th) + dy * math.cos(self.th))
            if 0 < ahead < o["r"] + 0.6 and side < o["r"] + 0.1:
                d_cm = max(0.0, ahead - o["r"]) * 100
                if rng_cm is None or d_cm < rng_cm:
                    rng_cm, small = d_cm, o["small"]
        return Senses(cues, light, level, blast, rng_cm, small)

    def step(self, a: dict) -> None:
        self.t += 1
        self.lamp = a["lamp"]
        if self.busy > 0:  # claw / head is working
            self.busy -= 1
            if self.busy == 0 and self.pend is not None:
                o, how = self.pend
                if how == "grab":
                    self.obst.remove(o)
                else:
                    o["y"] += 0.3 * (1 if self.r.random() < 0.5 else -1)
                self.cleared += 1
                self.pend = None
            return
        if a["tool"]:
            tgt = min(
                self.obst, key=lambda o: math.hypot(o["x"] - self.x, o["y"] - self.y), default=None
            )
            if (
                tgt is not None
                and math.hypot(tgt["x"] - self.x, tgt["y"] - self.y) - tgt["r"] < 0.2
            ):
                self.busy, self.pend = 3, (tgt, a["tool"])
            return
        self.th += a["turn"]
        nx = self.x + a["speed"] * self.STEP * math.cos(self.th)
        ny = self.y + a["speed"] * self.STEP * math.sin(self.th)
        if any(math.hypot(o["x"] - nx, o["y"] - ny) < o["r"] + 0.08 for o in self.obst):
            self.bumps += 1
            return
        self.x, self.y = max(-0.2, min(4.0, nx)), max(-1.5, min(1.5, ny))

    def done(self) -> bool:
        return self._dist() < 0.25

    def snapshot(self) -> dict:
        """Everything the dashboard draws."""
        return {
            "robot": [round(self.x, 3), round(self.y, 3), round(self.th, 3)],
            "person": [round(self.person[0], 3), round(self.person[1], 3)],
            "obstacles": [
                [round(o["x"], 3), round(o["y"], 3), o["r"], o["small"]] for o in self.obst
            ],
            "dark_x": self.dark_x,
            "lamp": self.lamp,
            "t": self.t,
            "found": self.done(),
            "bumps": self.bumps,
            "cleared": self.cleared,
        }


def run_cave(
    seed: int,
    mode: str = "full",
    tools: bool = True,
    steer: str = "connectome",
    trace: bool = False,
    audio_sigma: float = 0.35,
    hidden: bool = True,
) -> tuple[bool, int, int, int]:
    """One cave, as fast as it runs. Returns (reached, steps, obstacles cleared, bumps)."""
    w, b = Cave(seed, audio_sigma, hidden), Brain(mode, tools, steer)
    while w.t < w.MAXT and not w.done():
        s = w.senses()
        a = b.decide(s)
        if trace and w.t % 20 == 0:
            ks = ",".join(sorted({c.kind for c in s.cues})) or "-"
            act = a["tool"] or (
                "retreat" if a["speed"] < 0 else "walk" if a["speed"] > 0.5 else "search/slow"
            )
            rng = None if s.range_cm is None else round(s.range_cm)
            print(
                f"t={w.t:3d} pos=({w.x:4.2f},{w.y:5.2f}) {s.light:6s} "
                f"lamp={'on ' if a['lamp'] else 'off'} cues=[{ks:15s}] "
                f"sound={s.sound_level:9s} range={rng} -> {act}"
            )
        w.step(a)
    return w.done(), w.t, w.cleared, w.bumps


def _row(label: str, results: list, n: int) -> str:
    ok = [r for r in results if r[0]]
    steps = np.mean([r[1] for r in ok]) if ok else float("nan")
    return (
        f"{label:<32}{100 * len(ok) / n:13.0f}%{steps:12.0f}"
        f"{np.mean([r[3] for r in results]):11.1f}{np.mean([r[2] for r in results]):12.2f}"
    )


HEADER = f"{'':<32}{'reached':>14}{'mean steps':>12}{'bumps/run':>11}{'cleared/run':>12}"


def evaluate(n: int = 100, steer: str = "connectome") -> None:
    """Which senses does the rescue need? (with one brain)"""
    rows = [
        ("all senses (full)", "full", True),
        ("camera waving only", "vision", True),
        ("microphone only", "audio", True),
        ("thermal only", "thermal", True),
        ("camera + microphone", "vision+audio", True),
        ("full, but no claw (push only)", "full", False),
    ]
    for title, hidden in (
        ("A. person HIDDEN behind two boulders (rocks block camera and heat, not sound)", True),
        ("B. person in OPEN VIEW (boulders to the side), dark past 1.2 m", False),
    ):
        print(f"\n{title}\n   brain: {steer}; {n} caves per row; blast at step 60")
        print(HEADER)
        for label, mode, tools in rows:
            R = [run_cave(s, mode, tools, steer, hidden=hidden) for s in range(n)]
            print(_row(label, R, n))


def compare_brains(n: int = 100, mode: str = "full", hidden: bool = False) -> None:
    """Does the fly's wiring matter? Every brain on the same caves."""
    from .brain import BRAINS

    where = "hidden behind boulders" if hidden else "in open view"
    print(f"\nC. every brain, senses '{mode}', person {where}; {n} caves per row")
    print(HEADER)
    for steer in BRAINS:
        R = [run_cave(s, mode, True, steer, hidden=hidden) for s in range(n)]
        print(_row(steer, R, n))
