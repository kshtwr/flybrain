"""The simulated cave: tests the decision logic and the steering, not the real world.

A 4 m x 3 m cave. The robot starts at (0, 0) facing +x. A person (warm, calling, waving, and
with a scent) is about 3 m away behind two boulders. Past x = 1.2 m it is dark. A blast goes
off at step 60. A gas leak sits near the straight route.

Vision needs line of sight and light; thermal needs line of sight. Hearing, target smell and
hazard smell follow demos/disaster-navigation's sensor models: the call reaches both ears,
weaker with distance and with every boulder in the way, louder in the ear on the person's side;
each smell falls off with the WALKING distance to its source (around boulders, not through
them), the target's slowly, the gas's within 1 m. Time spent in gas adds up as exposure,
whether or not the dog can smell it. Its numbers describe the simulator.
"""

from __future__ import annotations

import math
import random
from collections import deque

import numpy as np

from .brain import DT, Brain, Senses
from .perception import Cue, stereo_cue, wrap

CELL = 0.1  # m, grid for the smell fields
X0, X1, Y0, Y1 = -0.2, 4.0, -1.5, 1.5  # the cave's walls
ODOR_LEN = 3.0  # m: target smell = exp(-walking distance / ODOR_LEN)
HAZARD_REACH = 1.0  # m: gas = (1 - walking distance / HAZARD_REACH)^2 inside this
SOUND_FALLOFF = 0.64  # per m: level = 0.72^boulders / (1 + SOUND_FALLOFF * distance)
SOUND_PER_BOULDER = 0.72
ANTENNA_AHEAD, ANTENNA_APART = 0.12, 0.16  # m


class Cave:
    STEP, MAXT, BLAST_T = 0.03, 500, 60  # metres per tick at full speed; ticks; blast tick

    def __init__(
        self, seed: int, ear_noise: float = 0.01, hidden: bool = True, hazard: bool = True
    ):
        r = self.r = random.Random(seed)
        self.seed = seed
        self.person = (r.uniform(3.0, 3.6), r.uniform(-0.6, 0.6))
        self.dark_x, self.ear_noise = 1.2, ear_noise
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
        # the gas leak: about half way, just beside the straight line to the person
        f, side = r.uniform(0.4, 0.55), r.choice((-1, 1)) * r.uniform(0.1, 0.3)
        self.hazard = (self.person[0] * f, self.person[1] * f + side) if hazard else None
        self.x = self.y = self.th = 0.0
        self.t, self.busy, self.pend, self.lamp = 0, 0, None, False
        self.cleared, self.bumps, self.exposure = 0, 0, 0.0
        self._fields()

    # ---- smell fields: walking distance on a 10 cm grid (4-connected, as disaster-navigation)
    def _cell(self, x: float, y: float) -> tuple[int, int]:
        nx, ny = round((X1 - X0) / CELL), round((Y1 - Y0) / CELL)
        return (
            min(nx - 1, max(0, int((x - X0) / CELL))),
            min(ny - 1, max(0, int((y - Y0) / CELL))),
        )

    def _walk_dist(self, src: tuple[float, float]) -> np.ndarray:
        nx, ny = round((X1 - X0) / CELL), round((Y1 - Y0) / CELL)
        xs = X0 + (np.arange(nx) + 0.5) * CELL
        ys = Y0 + (np.arange(ny) + 0.5) * CELL
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        rock = np.zeros((nx, ny), bool)
        for o in self.obst:
            rock |= np.hypot(gx - o["x"], gy - o["y"]) < o["r"]
        d = np.full((nx, ny), np.inf)
        start = self._cell(*src)
        d[start] = 0.0
        q = deque([start])
        while q:
            i, j = q.popleft()
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < nx and 0 <= b < ny and not rock[a, b] and d[a, b] == np.inf:
                    d[a, b] = d[i, j] + CELL
                    q.append((a, b))
        return d

    def _fields(self) -> None:
        """Recomputed whenever a boulder is moved or taken away."""
        self.odor_field = np.exp(-self._walk_dist(self.person) / ODOR_LEN)
        if self.hazard is None:
            self.hazard_field = np.zeros_like(self.odor_field)
        else:
            d = self._walk_dist(self.hazard)
            self.hazard_field = np.where(d < HAZARD_REACH, (1 - d / HAZARD_REACH) ** 2, 0.0)

    def _sample(self, field: np.ndarray, x: float, y: float) -> float:
        """The field between grid points (bilinear), so a small step changes the reading."""
        fx = min(max((x - X0) / CELL - 0.5, 0.0), field.shape[0] - 1.001)
        fy = min(max((y - Y0) / CELL - 0.5, 0.0), field.shape[1] - 1.001)
        i, j = int(fx), int(fy)
        u, v = fx - i, fy - j
        f = field[i : i + 2, j : j + 2]
        return float(
            f[0, 0] * (1 - u) * (1 - v)
            + f[1, 0] * u * (1 - v)
            + f[0, 1] * (1 - u) * v
            + f[1, 1] * u * v
        )

    def antennae(self, field: np.ndarray) -> tuple[float, float]:
        """Readings at the left and right antenna: ANTENNA_AHEAD in front of the body centre,
        ANTENNA_APART apart (two sniff points, as a fly's two antennae)."""
        c, s = math.cos(self.th), math.sin(self.th)
        hx, hy = self.x + ANTENNA_AHEAD * c, self.y + ANTENNA_AHEAD * s
        h = ANTENNA_APART / 2  # left = +90 degrees from the heading
        return (
            self._sample(field, hx - h * s, hy + h * c),
            self._sample(field, hx + h * s, hy - h * c),
        )

    def odor_here(self) -> float:
        return self._sample(self.odor_field, self.x, self.y)

    def hazard_here(self) -> float:
        return self._sample(self.hazard_field, self.x, self.y)

    def _dist(self) -> float:
        return math.hypot(self.person[0] - self.x, self.person[1] - self.y)

    def _boulders_between(self) -> int:
        px, py = self.person
        dx, dy = px - self.x, py - self.y
        L2 = dx * dx + dy * dy
        n = 0
        for o in self.obst:
            u = max(0, min(1, ((o["x"] - self.x) * dx + (o["y"] - self.y) * dy) / L2))
            if math.hypot(o["x"] - (self.x + u * dx), o["y"] - (self.y + u * dy)) < o["r"]:
                n += 1
        return n

    def _los(self) -> bool:
        return self._boulders_between() == 0

    def ears(self, ang: float, dist: float) -> tuple[float, float]:
        """Left and right levels of the person's call (0 between calls)."""
        if (self.t % 24) >= 8:
            return 0.0, 0.0
        level = SOUND_PER_BOULDER ** self._boulders_between() / (1 + SOUND_FALLOFF * dist)
        g = self.r.gauss
        left = level * (1 + math.sin(ang)) / 2 + g(0, self.ear_noise)
        right = level * (1 - math.sin(ang)) / 2 + g(0, self.ear_noise)
        return max(0.0, left), max(0.0, right)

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
        self.left, self.right = self.ears(ang, dist)
        heard = stereo_cue(self.left, self.right)  # "help!", from the two ears
        if heard is not None:
            cues.append(heard)
        blast = self.t == self.BLAST_T
        level = "very_loud" if blast else "talking" if calling else "quiet"
        rng_cm, small = None, True  # range sensor
        for o in self.obst:  # "will my body hit this if I keep walking straight?"
            dx, dy = o["x"] - self.x, o["y"] - self.y
            ahead = dx * math.cos(self.th) + dy * math.sin(self.th)
            side = abs(-dx * math.sin(self.th) + dy * math.cos(self.th))
            if -o["r"] < ahead < o["r"] + 0.6 and side < o["r"] + 0.1:  # incl. at its flank
                d_cm = max(0.0, ahead - o["r"]) * 100
                if rng_cm is None or d_cm < rng_cm:
                    rng_cm, small = d_cm, o["small"]
        return Senses(
            cues,
            light,
            level,
            blast,
            rng_cm,
            small,
            odor=self.antennae(self.odor_field),
            hazard=self.antennae(self.hazard_field),
        )

    def step(self, a: dict) -> None:
        self.t += 1
        self.exposure += self.hazard_here() * DT  # counts whether or not the dog smells it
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
                self._fields()  # the smells now flow where the boulder was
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
            # not within reach yet (the range sensor measures along the heading, reach is
            # measured straight): creep closer instead of standing there forever
            a = dict(a, turn=0.0, speed=0.3)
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
            "hazard": None if self.hazard is None else [round(v, 3) for v in self.hazard],
            "hazard_reach": HAZARD_REACH,
            "exposure": round(self.exposure, 3),
        }


def run_cave(
    seed: int,
    mode: str = "full",
    tools: bool = True,
    steer: str = "connectome",
    trace: bool = False,
    ear_noise: float = 0.01,
    hidden: bool = True,
    hazard: bool = True,
) -> tuple[bool, int, int, int, float]:
    """One cave, as fast as it runs.
    Returns (reached, steps, obstacles cleared, bumps, gas exposure in concentration-seconds)."""
    w, b = Cave(seed, ear_noise, hidden, hazard), Brain(mode, tools, steer)
    while w.t < w.MAXT and not w.done():
        s = w.senses()
        a = b.decide(s)
        if trace and w.t % 20 == 0:
            ks = ",".join(sorted({c.kind for c in s.cues})) or "-"
            act = a["tool"] or b.state
            rng = None if s.range_cm is None else round(s.range_cm)
            print(
                f"t={w.t:3d} pos=({w.x:4.2f},{w.y:5.2f}) {s.light:6s} "
                f"cues=[{ks:15s}] ears={w.left:.2f}/{w.right:.2f} "
                f"smell={s.odor[0]:.2f}/{s.odor[1]:.2f} gas={s.hazard[0]:.2f}/{s.hazard[1]:.2f} "
                f"range={rng} -> {act}"
            )
        w.step(a)
    return w.done(), w.t, w.cleared, w.bumps, w.exposure


def _row(label: str, results: list, n: int) -> str:
    ok = [r for r in results if r[0]]
    steps = np.mean([r[1] for r in ok]) if ok else float("nan")
    return (
        f"{label:<32}{100 * len(ok) / n:9.0f}%{steps:12.0f}"
        f"{np.mean([r[3] for r in results]):11.1f}{np.mean([r[2] for r in results]):12.2f}"
        f"{np.mean([r[4] for r in results]):11.2f}"
    )


HEADER = (
    f"{'':<32}{'reached':>10}{'mean steps':>12}{'bumps/run':>11}{'cleared/run':>12}{'gas dose':>11}"
)

ROWS = [
    ("all senses (full)", "full", True),
    ("camera waving only", "vision", True),
    ("hearing only", "hearing", True),
    ("thermal only", "thermal", True),
    ("target smell only", "smell", True),
    ("camera + hearing", "vision+hearing", True),
    ("hearing + both smells", "hearing+smell", True),
    ("full, no hazard smell", "full-no-hazard", True),
    ("full, but no claw (push only)", "full", False),
]


def evaluate(n: int = 100, steer: str = "connectome") -> None:
    """Which senses does the rescue need? (with one brain)"""
    for title, hidden in (
        (
            "A. person HIDDEN behind two boulders (rocks block sight and heat, not sound or smell)",
            True,
        ),
        ("B. person in OPEN VIEW (boulders to the side), dark past 1.2 m", False),
    ):
        print(
            f"\n{title}\n   brain: {steer}; {n} caves per row; gas leak near the route; "
            "blast at step 60; gas dose = concentration-seconds breathed"
        )
        print(HEADER)
        for label, mode, tools in ROWS:
            R = [run_cave(s, mode, tools, steer, hidden=hidden) for s in range(n)]
            print(_row(label, R, n))
    print("\nD. scenario A, but noisy ears (4x the noise: the direction of a call is unsure):")
    print(HEADER)
    for label, mode in (("hearing only", "hearing"), ("all senses (full)", "full")):
        R = [run_cave(s, mode, True, steer, ear_noise=0.04) for s in range(n)]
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
