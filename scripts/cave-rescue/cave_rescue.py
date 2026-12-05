#!/usr/bin/env python3
"""
cave_rescue.py -- a cave-rescue behavior stack for the Bittle robot dog, plus a simulator to test it.
Needs only numpy.  (The Flydeck demo built from this file, with the fly pursuit circuit steering,
is demos/cave-rescue.)

  python3 cave_rescue.py --selftest        # checks each perception function on synthetic data
  python3 cave_rescue.py --eval            # sim: which senses does the rescue need? (100 caves each)
  python3 cave_rescue.py --trace 3         # print what the robot does in one simulated cave

LAYERS (each one is a separate piece you can swap or test)
  1. PERCEPTION  turns raw sensor data into "cues" (a bearing + a confidence):
       light_level()      camera brightness            -> dark / dim / bright
       WaveDetector       camera frames                -> person waving (motion that reverses direction)
       SoundAnalyzer      microphone samples           -> quiet / talking / loud / very_loud + blast
       voice_like()       microphone samples           -> is this a human voice?  (NOT word recognition)
       stereo_cue()       left + right ear levels      -> bearing of a call for help  (HEARING)
       thermal_cue()      thermal camera grid          -> warm body bearing
       obstacle_cue()     range sensor                 -> something in the way
       Trend              smell readings over time     -> getting stronger or weaker?
     plus two smells read at a left and a right antenna: TARGET SMELL (the person's scent) and
     HAZARD SMELL (gas).
  2. BRAIN       fuses cues, decides: approach / retreat from a blast or strong gas / go around gas /
                 clear an obstacle / sniff toward the scent / search
  3. ROBOT       RobotAdapter: the only part that talks to the real dog (TODO: fill in from the repo)

HEARING, TARGET SMELL, HAZARD SMELL  (sensor models from demos/disaster-navigation, adapted)
  * Hearing: the call reaches both ears, weaker with distance (1 / (1 + 0.64 d)) and by 0.72 for
    every boulder in the way, louder in the ear on the person's side.  Two ears give the side,
    not front-from-back.
  * Each smell falls off with the WALKING distance to its source (around boulders, not through
    them): the scent as exp(-d / 3 m), the gas as (1 - d / 1 m)^2 within 1 m.  Time spent in
    gas adds up as a DOSE, whether or not the dog can smell it.
  * Two sniff points 16 cm apart (as a fly's two antennae) say which side a smell is stronger
    on.  disaster-navigation reads one value; with one nose the dog could not tell which side
    the gas was on and walked into it half the time (it breathed MORE gas than with no hazard
    sense at all), so this adds the second point.

HONEST LIMITS
  * The perception code is conventional signal processing. For the hackathon's "the fly brain has to
    matter" rule, the STEERING (Brain.steer) is where the fly circuits go: pursuit for the waving
    person / warm body / call, escape for the blast, the mushroom-body learner for new stimuli.
    Following a scent (sniff) and bending around gas are plain code here too.
  * "Help" WORD recognition is not here: needs a keyword spotter (Edge Impulse on the XIAO board, or
    Vosk on the laptop). voice_like() only says "a human voice is present".
  * The simulator tests the decision logic, not the real world.  Its numbers describe the simulator.
"""
import argparse
import math
import random
import sys
from collections import deque
from dataclasses import dataclass, field

import numpy as np


def wrap(a):
    """Wrap an angle to -pi..pi."""
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Cue:
    kind: str        # 'help' | 'wave' | 'warm'
    bearing: float   # radians relative to where the robot faces; + = to the left
    conf: float      # 0..1


# ================================================================= 1. PERCEPTION
def light_level(gray, dark=40, dim=90):
    """gray: camera image, 0-255.  Returns ('dark'|'dim'|'bright', mean brightness)."""
    m = float(np.mean(gray))
    return ("dark" if m < dark else "dim" if m < dim else "bright"), m


class WaveDetector:
    """Waving = motion whose horizontal direction keeps reversing.  Walking past, or camera
    noise, does not reverse, so it is ignored.  Feed it one grayscale frame per tick (~10 Hz)."""

    def __init__(self, fov_deg=60, history=16, min_reversals=3, min_area=0.01, thresh=25):
        self.fov, self.min_rev, self.min_area, self.thresh = math.radians(fov_deg), min_reversals, min_area, thresh
        self.prev, self.xs = None, deque(maxlen=history)

    def update(self, gray):
        g = gray.astype(np.float32)
        if self.prev is None:
            self.prev = g
            return None
        mask = np.abs(g - self.prev) > self.thresh
        self.prev = g
        if mask.mean() < self.min_area:
            self.xs.append(None)
            return None
        cx = np.nonzero(mask)[1].mean() / g.shape[1]          # 0 = left edge, 1 = right edge
        self.xs.append(cx)
        seq = [v for v in self.xs if v is not None]
        if len(seq) < 6:
            return None
        v = np.diff(seq)
        v = v[np.abs(v) > 0.01]                                # ignore jitter
        if len(v) < 2:
            return None
        reversals = int(np.sum(np.sign(v[1:]) != np.sign(v[:-1])))
        if reversals >= self.min_rev:
            return Cue("wave", (0.5 - cx) * self.fov, min(1.0, reversals / 6))
        return None


class SoundAnalyzer:
    """Loudness levels in dBFS (0 dB = loudest the mic can record).  Tune the numbers on YOUR mic."""
    LEVELS = [("quiet", -50), ("talking", -30), ("loud", -15)]        # above the last one: very_loud

    def __init__(self):
        self.baseline = None

    def analyze(self, samples):
        """samples: float array in -1..1.  Returns (level name, dB, blast?)."""
        db = 20 * math.log10(float(np.sqrt(np.mean(np.square(samples)))) + 1e-9)
        jump = 0.0 if self.baseline is None else db - self.baseline
        blast = db > -15 or (jump >= 25 and db > -25)       # very loud, or a sudden jump to loud
        if not blast:                                        # only learn the background from non-blasts
            self.baseline = db if self.baseline is None else 0.95 * self.baseline + 0.05 * db
        level = "very_loud"
        for name, top in self.LEVELS:
            if db < top:
                level = name
                break
        return level, db, blast


def voice_like(samples, sr=16000, min_db=-50, band=(300, 3400), min_frac=0.6):
    """Is most of the sound energy in the human speech band?  (Says a voice is plausible;
    it does NOT recognise the word 'help'.)"""
    db = 20 * math.log10(float(np.sqrt(np.mean(np.square(samples)))) + 1e-9)
    if db < min_db:
        return False
    spec = np.abs(np.fft.rfft(samples * np.hanning(len(samples)))) ** 2
    f = np.fft.rfftfreq(len(samples), 1 / sr)
    return float(spec[(f >= band[0]) & (f <= band[1])].sum() / (spec.sum() + 1e-12)) >= min_frac


def stereo_cue(left, right, min_level=0.02):
    """HEARING.  Two ears: the louder side gives the direction.  left, right: levels 0..1.
    Ear model: left = level * (1 + sin(bearing)) / 2 (1 - sin on the right), so
    sin(bearing) = (left - right) / (left + right).  Cannot tell front from back."""
    total = left + right
    if total < min_level:
        return None
    s = max(-1.0, min(1.0, (left - right) / total))
    return Cue("help", math.asin(s), min(1.0, 3.0 * total))


class Trend:
    """Is a smell getting stronger?  Mean of the last n readings minus the mean of the n before."""

    def __init__(self, n=4):
        self.n, self.values = n, deque(maxlen=2 * n)

    def reset(self):
        self.values.clear()

    def add(self, value):
        self.values.append(value)
        if len(self.values) < 2 * self.n:
            return None
        v = list(self.values)
        return float(np.mean(v[self.n:]) - np.mean(v[:self.n]))


def thermal_cue(grid, fov_deg=60, delta=4.0, min_pixels=2):
    """grid: HxW temperatures in deg C (e.g. an 8x8 AMG8833).  Finds pixels clearly warmer than
    the room.  Add a plausibility check (28-38 C) if sunlit rocks or lamps fool it."""
    amb = float(np.median(grid))
    hot = grid > amb + delta
    if hot.sum() < min_pixels:
        return None
    cx = (np.nonzero(hot)[1].mean() + 0.5) / grid.shape[1]
    conf = min(1.0, float(grid[hot].mean() - amb) / 10)
    return Cue("warm", (0.5 - cx) * math.radians(fov_deg), conf)


def obstacle_cue(range_cm, stop_cm=12):
    """Range sensor reading in cm (None = nothing seen).  True = blocked."""
    return range_cm is not None and range_cm < stop_cm


# ================================================================= 2. BRAIN
DT = 0.1    # seconds per decision


@dataclass
class Senses:
    cues: list = field(default_factory=list)
    light: str = "bright"
    sound_level: str = "quiet"
    blast: bool = False
    range_cm: float = None
    obstacle_small: bool = True
    odor: tuple = None      # TARGET SMELL 0..1 at the (left, right) antenna; None = no nose
    hazard: tuple = None    # HAZARD SMELL 0..1 at the (left, right) antenna; None = no nose


SENSES = ("wave", "help", "warm", "smell", "hazard")     # waving, hearing, heat, the two smells


class Brain:
    WEIGHTS = {"help": 1.0, "wave": 1.0, "warm": 1.2}
    MODES = {"full": set(SENSES), "full-no-hazard": set(SENSES) - {"hazard"}, "vision": {"wave"},
             "hearing": {"help"}, "thermal": {"warm"}, "smell": {"smell"},
             "vision+hearing": {"wave", "help"}, "hearing+smell": {"help", "smell", "hazard"}}
    HAZARD_BACK = 0.6                     # gas this strong: back out
    HAZARD_TURN = 0.03                    # this strong: bend the path away from the stronger side
    DETOUR_STEP, DETOUR_MAX = 0.12, 1.6   # rad added per tick, and at most
    DETOUR_DECAY = 0.97                   # per tick in clear air

    def __init__(self, mode="full", tools=True):
        self.use, self.tools = self.MODES[mode], tools
        self.freeze, self.mem, self.hd, self.scan_dir, self.t = 0, None, 0.0, 1, 0
        self.odor_trend, self.detour, self.casting = Trend(), 0.0, 0
        self.state = "search"

    def steer(self, bearing):
        """Turn rate toward a target.  >>> REPLACE with the fly pursuit circuit <<<
        (demos/cave-rescue does: flybrain_models.pursuit.PursuitCircuit)"""
        return max(-0.3, min(0.3, 2.0 * bearing))

    def _hazard(self, s):
        """HAZARD SMELL: while there is gas, bend the path further away from the antenna that
        smells more; in clear air slowly straighten out.  True = too strong: back out now."""
        if "hazard" not in self.use or s.hazard is None:
            return False
        left, right = s.hazard
        level = (left + right) / 2
        if level >= self.HAZARD_TURN:
            away = 1 if right > left else -1                  # stronger on the right: bend left (+)
            self.detour = max(-self.DETOUR_MAX, min(self.DETOUR_MAX, self.detour + away * self.DETOUR_STEP))
        elif level < self.HAZARD_TURN / 2:
            self.detour *= self.DETOUR_DECAY
        return level >= self.HAZARD_BACK

    def decide(self, s):
        """Returns dict: turn (rad/tick), speed (-1..1), tool (None|'grab'|'push'), lamp (bool)."""
        self.t += 1
        a = {"turn": 0.0, "speed": 0.0, "tool": None, "lamp": s.light == "dark"}
        if s.blast and self.freeze == 0:                      # NEGATIVE stimulus: back away
            self.freeze = 8
        if self._hazard(s) and self.freeze == 0:              # too much gas: back out, then go round
            self.freeze = 4
        if self.freeze > 0:
            self.freeze -= 1
            a["speed"] = -0.8
            self.state = "retreat"
            return a
        # ---- fuse the cues into one bearing (confidence-weighted average of directions)
        sx = sy = tot = 0.0
        for c in s.cues:
            if c.kind in self.use:
                w = self.WEIGHTS[c.kind] * c.conf
                sx, sy, tot = sx + w * math.cos(c.bearing), sy + w * math.sin(c.bearing), tot + w
        if tot > 0.15:                                        # remember the target in the dog's own
            self.mem = (self.hd + math.atan2(sy, sx), self.t)  # compass frame, so it survives pauses
        have = self.mem is not None and self.t - self.mem[1] < 30
        # ---- blocked path: clear it with the claw (small) or shove it with the head (big)
        if obstacle_cue(s.range_cm):
            a["tool"] = "grab" if (self.tools and s.obstacle_small) else "push"
            self.state = "clear"
            return a
        odor = s.odor if "smell" in self.use else None
        level = None if odor is None else (odor[0] + odor[1]) / 2
        change = None if level is None else self.odor_trend.add(level)
        if have:                                              # approach, bent round any gas
            bearing = wrap(self.mem[0] - self.hd + self.detour)
            a["turn"] = self.steer(bearing)
            a["speed"] = (1.0 if abs(bearing) < 0.35 else 0.3) * (0.7 if s.sound_level == "loud" else 1.0)
            self.state = "detour" if abs(self.detour) > 0.2 else "approach"
        elif level is not None and level > 0.01:              # TARGET SMELL: sniff toward the scent
            if self.casting > 0:                              # it got weaker: turning round
                self.casting -= 1
                a["turn"], a["speed"] = 0.25 * self.scan_dir, 0.1
            elif change is not None and change < 0:
                self.casting = 6
                self.odor_trend.reset()
            else:                                             # on, toward the stronger antenna
                side = (odor[0] - odor[1]) / (odor[0] + odor[1])
                a["turn"], a["speed"] = max(-0.25, min(0.25, 10 * side)) + 0.1 * self.detour, 0.8
            self.state = "sniff"
        else:                                                 # nothing known: sweep and creep
            if self.t % 40 == 0:
                self.scan_dir *= -1
            a["turn"], a["speed"] = 0.15 * self.scan_dir, 0.25
            self.state = "search"
        self.hd += a["turn"]
        return a


# ================================================================= 3. ROBOT (fill in)
class RobotAdapter:
    """The ONLY class that touches the real dog.  Fill these in from the flybrain repo's robot API
    (docs/adding-a-demo.md) and the Bittle X+Arm skill commands, then call Brain.decide() in a loop.
    demos/cave-rescue/src/cave_rescue/gaits.py does this for the walking gaits."""

    def drive(self, speed, turn):        raise NotImplementedError("walk / retreat / turn the dog")
    def lamp(self, on):                  raise NotImplementedError("headlamp (or LED) on/off")
    def tool(self, which):               raise NotImplementedError("'grab' = arm gripper, 'push' = head/mouth shove")


# ================================================================= SIMULATOR
CELL = 0.1                                    # m, grid for the smell fields
X0, X1, Y0, Y1 = -0.2, 4.0, -1.5, 1.5         # the cave's walls
ODOR_LEN = 3.0                                # m: scent = exp(-walking distance / ODOR_LEN)
HAZARD_REACH = 1.0                            # m: gas = (1 - walking distance / reach)^2 inside it
SOUND_FALLOFF, SOUND_PER_BOULDER = 0.64, 0.72
ANTENNA_AHEAD, ANTENNA_APART = 0.12, 0.16     # m


class Cave:
    """A 4 m x 3 m cave.  Robot starts at (0,0) facing +x.  A person (warm, calling, waving, with a
    scent) is 3 m away behind two boulders.  Past x=1.2 m it is dark.  A blast goes off at step 60.
    A gas leak sits near the straight route.  Vision needs line of sight + light; thermal needs line
    of sight; sound and smell go around rocks."""
    STEP, MAXT, BLAST_T = 0.03, 500, 60

    def __init__(self, seed, ear_noise=0.01, hidden=True, hazard=True):
        r = self.r = random.Random(seed)
        self.person = (r.uniform(3.0, 3.6), r.uniform(-0.6, 0.6))
        self.dark_x, self.ear_noise = 1.2, ear_noise
        off = 0.0 if hidden else 0.7          # hidden=False: boulders sit beside the path, not on it
        self.obst = [{"x": self.person[0] * t + r.uniform(-.05, .05), "y": self.person[1] * t + r.uniform(-.05, .05) + off,
                      "r": 0.12, "small": r.random() < 0.5} for t in (0.35, 0.65)]
        f, side = r.uniform(0.4, 0.55), r.choice((-1, 1)) * r.uniform(0.1, 0.3)   # gas: half way, beside the line
        self.hazard = (self.person[0] * f, self.person[1] * f + side) if hazard else None
        self.x = self.y = self.th = 0.0
        self.t, self.busy, self.pend, self.lamp = 0, 0, None, False
        self.cleared, self.bumps, self.exposure = 0, 0, 0.0
        self.left = self.right = 0.0
        self._fields()

    # ---- smell: walking distance on a 10 cm grid (4-connected, as disaster-navigation)
    def _walk_dist(self, src):
        nx, ny = round((X1 - X0) / CELL), round((Y1 - Y0) / CELL)
        gx, gy = np.meshgrid(X0 + (np.arange(nx) + 0.5) * CELL, Y0 + (np.arange(ny) + 0.5) * CELL, indexing="ij")
        rock = np.zeros((nx, ny), bool)
        for o in self.obst:
            rock |= np.hypot(gx - o["x"], gy - o["y"]) < o["r"]
        d = np.full((nx, ny), np.inf)
        start = (min(nx - 1, max(0, int((src[0] - X0) / CELL))), min(ny - 1, max(0, int((src[1] - Y0) / CELL))))
        d[start] = 0.0
        q = deque([start])
        while q:
            i, j = q.popleft()
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < nx and 0 <= b < ny and not rock[a, b] and d[a, b] == np.inf:
                    d[a, b] = d[i, j] + CELL
                    q.append((a, b))
        return d

    def _fields(self):
        """Recomputed whenever a boulder is moved or taken away."""
        self.odor_field = np.exp(-self._walk_dist(self.person) / ODOR_LEN)
        self.hazard_field = np.zeros_like(self.odor_field)
        if self.hazard is not None:
            d = self._walk_dist(self.hazard)
            self.hazard_field = np.where(d < HAZARD_REACH, (1 - d / HAZARD_REACH) ** 2, 0.0)

    def _sample(self, fld, x, y):
        """The field between grid points (bilinear), so a small step changes the reading."""
        fx = min(max((x - X0) / CELL - 0.5, 0.0), fld.shape[0] - 1.001)
        fy = min(max((y - Y0) / CELL - 0.5, 0.0), fld.shape[1] - 1.001)
        i, j = int(fx), int(fy)
        u, v = fx - i, fy - j
        f = fld[i:i + 2, j:j + 2]
        return float(f[0, 0] * (1 - u) * (1 - v) + f[1, 0] * u * (1 - v) + f[0, 1] * (1 - u) * v + f[1, 1] * u * v)

    def antennae(self, fld):
        """(left, right) readings at two sniff points in front of the body."""
        c, s = math.cos(self.th), math.sin(self.th)
        hx, hy, h = self.x + ANTENNA_AHEAD * c, self.y + ANTENNA_AHEAD * s, ANTENNA_APART / 2
        return self._sample(fld, hx - h * s, hy + h * c), self._sample(fld, hx + h * s, hy - h * c)

    def _dist(self):
        return math.hypot(self.person[0] - self.x, self.person[1] - self.y)

    def _boulders_between(self):
        px, py = self.person
        dx, dy = px - self.x, py - self.y
        L2 = dx * dx + dy * dy
        n = 0
        for o in self.obst:
            u = max(0, min(1, ((o["x"] - self.x) * dx + (o["y"] - self.y) * dy) / L2))
            if math.hypot(o["x"] - (self.x + u * dx), o["y"] - (self.y + u * dy)) < o["r"]:
                n += 1
        return n

    def _los(self):
        return self._boulders_between() == 0

    def ears(self, ang, dist):
        """HEARING: left and right levels of the person's call (0 between calls)."""
        if (self.t % 24) >= 8:
            return 0.0, 0.0
        level = SOUND_PER_BOULDER ** self._boulders_between() / (1 + SOUND_FALLOFF * dist)
        g = self.r.gauss
        return (max(0.0, level * (1 + math.sin(ang)) / 2 + g(0, self.ear_noise)),
                max(0.0, level * (1 - math.sin(ang)) / 2 + g(0, self.ear_noise)))

    def senses(self):
        g = self.r.gauss
        dist = self._dist()
        ang = wrap(math.atan2(self.person[1] - self.y, self.person[0] - self.x) - self.th)
        in_fov, los = abs(ang) < math.radians(30), self._los()
        light = "bright" if self.x < self.dark_x else "dark"
        cues = []
        lit = light == "bright" or (self.lamp and dist < 1.0)
        if los and lit and dist < 4 and in_fov and (self.t // 15) % 2 == 0:             # waving
            cues.append(Cue("wave", ang + g(0, 0.05), 0.9))
        if los and dist < 3.0 and in_fov:                                               # body heat
            cues.append(Cue("warm", ang + g(0, 0.08), min(1.0, 1.4 - dist / 3)))
        calling = (self.t % 24) < 8
        self.left, self.right = self.ears(ang, dist)                                    # "help!"
        heard = stereo_cue(self.left, self.right)
        if heard is not None:
            cues.append(heard)
        blast = self.t == self.BLAST_T
        level = "very_loud" if blast else "talking" if calling else "quiet"
        rng_cm, small = None, True                                                      # range sensor
        for o in self.obst:                       # "will my body hit this if I keep walking straight?"
            dx, dy = o["x"] - self.x, o["y"] - self.y
            ahead = dx * math.cos(self.th) + dy * math.sin(self.th)
            side = abs(-dx * math.sin(self.th) + dy * math.cos(self.th))
            if -o["r"] < ahead < o["r"] + 0.6 and side < o["r"] + 0.1:                  # incl. at its flank
                d_cm = max(0.0, ahead - o["r"]) * 100
                if rng_cm is None or d_cm < rng_cm:
                    rng_cm, small = d_cm, o["small"]
        return Senses(cues, light, level, blast, rng_cm, small,
                      odor=self.antennae(self.odor_field), hazard=self.antennae(self.hazard_field))

    def step(self, a):
        self.t += 1
        self.exposure += self._sample(self.hazard_field, self.x, self.y) * DT   # dose, smelled or not
        self.lamp = a["lamp"]
        if self.busy > 0:                                       # claw / head is working
            self.busy -= 1
            if self.busy == 0 and self.pend is not None:
                o, how = self.pend
                if how == "grab":
                    self.obst.remove(o)
                else:
                    o["y"] += 0.3 * (1 if self.r.random() < .5 else -1)
                self.cleared += 1
                self.pend = None
                self._fields()                                  # smells now flow where it was
            return
        if a["tool"]:
            tgt = min(self.obst, key=lambda o: math.hypot(o["x"] - self.x, o["y"] - self.y), default=None)
            if tgt is not None and math.hypot(tgt["x"] - self.x, tgt["y"] - self.y) - tgt["r"] < 0.2:
                self.busy, self.pend = 3, (tgt, a["tool"])
                return
            a = dict(a, turn=0.0, speed=0.3)   # not in reach yet: creep closer (was: stood there forever)
        self.th += a["turn"]
        nx, ny = self.x + a["speed"] * self.STEP * math.cos(self.th), self.y + a["speed"] * self.STEP * math.sin(self.th)
        if any(math.hypot(o["x"] - nx, o["y"] - ny) < o["r"] + 0.08 for o in self.obst):
            self.bumps += 1
            return
        self.x, self.y = max(-0.2, min(4.0, nx)), max(-1.5, min(1.5, ny))

    def done(self):
        return self._dist() < 0.25


def run_cave(seed, mode, tools=True, trace=False, ear_noise=0.01, hidden=True, hazard=True):
    """Returns (reached, steps, obstacles cleared, bumps, gas dose in concentration-seconds)."""
    w, b = Cave(seed, ear_noise, hidden, hazard), Brain(mode, tools)
    while w.t < w.MAXT and not w.done():
        s = w.senses()
        a = b.decide(s)
        if trace and w.t % 20 == 0:
            ks = ",".join(sorted({c.kind for c in s.cues})) or "-"
            rng = s.range_cm if s.range_cm is None else round(s.range_cm)
            print(f"t={w.t:3d} pos=({w.x:4.2f},{w.y:5.2f}) {s.light:6s} cues=[{ks:15s}] "
                  f"ears={w.left:.2f}/{w.right:.2f} scent={s.odor[0]:.2f}/{s.odor[1]:.2f} "
                  f"gas={s.hazard[0]:.2f}/{s.hazard[1]:.2f} range={rng} -> {a['tool'] or b.state}")
        w.step(a)
    return w.done(), w.t, w.cleared, w.bumps, w.exposure


# ================================================================= TESTS + EVALUATION
def selftest():
    rng = np.random.default_rng(0)
    ok = lambda name, cond: print(f"  [{'PASS' if cond else 'FAIL'}] {name}") or cond
    res = []
    res.append(ok("light: dark frame -> dark", light_level(np.full((48, 64), 10))[0] == "dark"))
    res.append(ok("light: bright frame -> bright", light_level(np.full((48, 64), 200))[0] == "bright"))

    def frames(xs):
        for x in xs:
            f = rng.normal(60, 3, (64, 64))
            f[26:38, int(x):int(x) + 12] = 230
            yield f
    wd, cue = WaveDetector(), None
    for f in frames(30 + 15 * np.sin(np.arange(30) * 1.3)):
        cue = wd.update(f) or cue
    res.append(ok("wave: back-and-forth motion detected", cue is not None))
    wd, cue = WaveDetector(), None
    for f in frames(np.linspace(2, 48, 30)):
        cue = wd.update(f) or cue
    res.append(ok("wave: person just walking past is NOT a wave", cue is None))
    wd, cue = WaveDetector(), None
    for _ in range(30):
        cue = wd.update(rng.normal(60, 3, (64, 64))) or cue
    res.append(ok("wave: camera noise alone is NOT a wave", cue is None))

    sr, t = 16000, np.arange(8000) / 16000
    tone = lambda A, f: A * np.sin(2 * np.pi * f * t)
    sa = SoundAnalyzer()
    names = [sa.analyze(tone(A, 1000))[0] for A in (0.001, 0.02, 0.1, 0.6)]
    res.append(ok(f"sound levels ordered {names}", names == ["quiet", "talking", "loud", "very_loud"]))
    sa = SoundAnalyzer()
    for _ in range(10):
        sa.analyze(tone(0.0005, 1000))
    res.append(ok("sound: someone starting to talk is NOT a blast", not sa.analyze(tone(0.02, 1000))[2]))
    res.append(ok("sound: sudden bang IS a blast", sa.analyze(tone(0.6, 1000))[2]))
    res.append(ok("voice: 1 kHz tone is voice-like", voice_like(tone(0.05, 1000), sr)))
    res.append(ok("voice: 50 Hz rumble is not", not voice_like(tone(0.05, 50), sr)))
    res.append(ok("voice: white noise is not", not voice_like(rng.normal(0, 0.05, 8000), sr)))
    c = stereo_cue(0.3, 0.1)
    res.append(ok("hearing: louder in the left ear -> bearing left (+)", c is not None and c.bearing > 0))
    res.append(ok("hearing: silence between calls -> nothing", stereo_cue(0.005, 0.005) is None))

    grid = rng.normal(20, 0.3, (8, 8))
    grid[3:5, 1:3] = 33
    c = thermal_cue(grid)
    res.append(ok("thermal: warm blob on the left -> bearing left (+)", c is not None and c.bearing > 0))
    res.append(ok("thermal: cold room -> nothing", thermal_cue(rng.normal(20, 0.3, (8, 8))) is None))
    res.append(ok("obstacle: 8 cm blocked, 40 cm clear", obstacle_cue(8) and not obstacle_cue(40) and not obstacle_cue(None)))

    tr = Trend(n=2)
    for v in (0.1, 0.1, 0.2):
        tr.add(v)
    res.append(ok("smell trend: rising readings -> stronger", tr.add(0.3) > 0))
    b = Brain("full")
    b.mem = (0.0, 0)
    for _ in range(5):
        b.decide(Senses(hazard=(0.05, 0.30)))
    res.append(ok("hazard smell: gas stronger on the right -> path bends left", b.detour > 0.3))
    res.append(ok("hazard smell: very strong gas -> back out", b.decide(Senses(hazard=(0.7, 0.7)))["speed"] < 0))
    b = Brain("smell")
    turns = [b.decide(Senses(odor=(0.42, 0.40)))["turn"] for _ in range(3)]
    res.append(ok("target smell: scent stronger on the left -> turns left", turns[-1] > 0))
    cave = Cave(0, hazard=False)
    o = cave.obst[0]
    bx, by = o["x"] - o["r"] - 0.05, o["y"]
    walk = -ODOR_LEN * math.log(cave._sample(cave.odor_field, bx, by))
    res.append(ok("smell flows around a boulder, not through it",
                  walk > math.hypot(cave.person[0] - bx, cave.person[1] - by)))
    print(f"\n{sum(res)}/{len(res)} checks passed")
    return all(res)


def evaluate(n=100):
    rows = [("all senses (full)", "full", True), ("camera waving only", "vision", True), ("hearing only", "hearing", True),
            ("thermal only", "thermal", True), ("target smell only", "smell", True),
            ("camera + hearing", "vision+hearing", True), ("hearing + both smells", "hearing+smell", True),
            ("full, no hazard smell", "full-no-hazard", True), ("full, but no claw (push only)", "full", False)]
    header = f"{'senses used':<30}{'reached person':>15}{'mean steps':>12}{'bumps/run':>11}{'cleared/run':>13}{'gas dose':>10}"

    def line(label, R):
        ok = [r for r in R if r[0]]
        return (f"{label:<30}{100*len(ok)/len(R):14.0f}%{(np.mean([r[1] for r in ok]) if ok else float('nan')):12.0f}"
                f"{np.mean([r[3] for r in R]):11.1f}{np.mean([r[2] for r in R]):13.2f}{np.mean([r[4] for r in R]):10.2f}")
    for title, hidden in (("A. person HIDDEN behind two boulders (rocks block sight and heat, not sound or smell)", True),
                          ("B. person in OPEN VIEW (boulders off to the side), but dark past 1.2 m", False)):
        print(f"\n{title}\n   {n} random caves per row; gas leak near the route; blast at step 60; "
              "gas dose = concentration-seconds breathed")
        print(header)
        for label, mode, tools in rows:
            print(line(label, [run_cave(s, mode, tools, hidden=hidden) for s in range(n)]))
    print("\nC. scenario A again, but noisy ears (4x the noise: the direction of a call is unsure):")
    print(header)
    for label, mode in (("hearing only", "hearing"), ("all senses (full)", "full")):
        print(line(label, [run_cave(s, mode, True, ear_noise=0.04) for s in range(n)]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--trace", type=int, default=None, help="seed of one cave to print step by step")
    ap.add_argument("--mode", default="full", choices=list(Brain.MODES))
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    elif a.eval:
        evaluate(a.n)
    elif a.trace is not None:
        print(run_cave(a.trace, a.mode, trace=True))
    else:
        ap.print_help()
