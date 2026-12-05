#!/usr/bin/env python3
"""
cave_rescue.py -- a cave-rescue behavior stack for the Bittle robot dog, plus a simulator to test it.
Needs only numpy.

  python3 cave_rescue.py --selftest        # checks each perception function on synthetic data
  python3 cave_rescue.py --eval            # sim: which sensors does the rescue need? (100 caves each)
  python3 cave_rescue.py --trace 3         # print what the robot does in one simulated cave

LAYERS (each one is a separate piece you can swap or test)
  1. PERCEPTION  turns raw sensor data into "cues" (a bearing + a confidence):
       light_level()      camera brightness            -> dark / dim / bright
       WaveDetector       camera frames                -> person waving (motion that reverses direction)
       SoundAnalyzer      microphone samples           -> quiet / talking / loud / very_loud + blast
       voice_like()       microphone samples           -> is this a human voice?  (NOT word recognition)
       thermal_cue()      thermal camera grid          -> warm body bearing
       obstacle_cue()     range sensor                 -> something in the way
  2. BRAIN       fuses cues, decides: approach / retreat from a blast / clear an obstacle / search
  3. ROBOT       RobotAdapter: the only part that talks to the real dog (TODO: fill in from the repo)

HONEST LIMITS
  * The perception code is conventional signal processing. For the hackathon's "the fly brain has to
    matter" rule, the STEERING (Brain.steer) is where the fly circuits go: pursuit for the waving
    person / warm body, escape for the blast, the mushroom-body learner for new stimuli.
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
@dataclass
class Senses:
    cues: list = field(default_factory=list)
    light: str = "bright"
    sound_level: str = "quiet"
    blast: bool = False
    range_cm: float = None
    obstacle_small: bool = True


class Brain:
    WEIGHTS = {"help": 1.0, "wave": 1.0, "warm": 1.2}
    MODES = {"full": {"help", "wave", "warm"}, "vision": {"wave"}, "audio": {"help"},
             "thermal": {"warm"}, "vision+audio": {"wave", "help"}}

    def __init__(self, mode="full", tools=True):
        self.use, self.tools = self.MODES[mode], tools
        self.freeze, self.mem, self.hd, self.scan_dir, self.t = 0, None, 0.0, 1, 0

    def steer(self, bearing):
        """Turn rate toward a target.  >>> REPLACE with the fly pursuit circuit <<<"""
        return max(-0.3, min(0.3, 2.0 * bearing))

    def decide(self, s):
        """Returns dict: turn (rad/tick), speed (-1..1), tool (None|'grab'|'push'), lamp (bool)."""
        self.t += 1
        a = {"turn": 0.0, "speed": 0.0, "tool": None, "lamp": s.light == "dark"}
        if s.blast and self.freeze == 0:                      # NEGATIVE stimulus: back away
            self.freeze = 8
        if self.freeze > 0:
            self.freeze -= 1
            a["speed"] = -0.8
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
            return a
        if have:
            bearing = wrap(self.mem[0] - self.hd)
            a["turn"] = self.steer(bearing)
            a["speed"] = (1.0 if abs(bearing) < 0.35 else 0.3) * (0.7 if s.sound_level == "loud" else 1.0)
        else:                                                 # nothing known: sweep and creep
            if self.t % 40 == 0:
                self.scan_dir *= -1
            a["turn"], a["speed"] = 0.15 * self.scan_dir, 0.25
        self.hd += a["turn"]
        return a


# ================================================================= 3. ROBOT (fill in)
class RobotAdapter:
    """The ONLY class that touches the real dog.  Fill these in from the flybrain repo's robot API
    (docs/adding-a-demo.md) and the Bittle X+Arm skill commands, then call Brain.decide() in a loop."""

    def drive(self, speed, turn):        raise NotImplementedError("walk / retreat / turn the dog")
    def lamp(self, on):                  raise NotImplementedError("headlamp (or LED) on/off")
    def tool(self, which):               raise NotImplementedError("'grab' = arm gripper, 'push' = head/mouth shove")


# ================================================================= SIMULATOR
class Cave:
    """A 4 m x 3 m cave.  Robot starts at (0,0) facing +x.  A person (warm, calling, waving) is
    3 m away behind two boulders.  Past x=1.2 m it is dark.  A blast goes off at step 60.
    Vision needs line of sight + light; thermal needs line of sight; sound goes around rocks."""
    STEP, MAXT, BLAST_T = 0.03, 500, 60

    def __init__(self, seed, audio_sigma=0.35, hidden=True):
        r = self.r = random.Random(seed)
        self.person = (r.uniform(3.0, 3.6), r.uniform(-0.6, 0.6))
        self.dark_x, self.sigma = 1.2, audio_sigma
        off = 0.0 if hidden else 0.7          # hidden=False: boulders sit beside the path, not on it
        self.obst = [{"x": self.person[0] * t + r.uniform(-.05, .05), "y": self.person[1] * t + r.uniform(-.05, .05) + off,
                      "r": 0.12, "small": r.random() < 0.5} for t in (0.35, 0.65)]
        self.x = self.y = self.th = 0.0
        self.t, self.busy, self.pend, self.lamp = 0, 0, None, False
        self.cleared, self.bumps = 0, 0

    def _dist(self):
        return math.hypot(self.person[0] - self.x, self.person[1] - self.y)

    def _los(self):
        px, py = self.person
        dx, dy = px - self.x, py - self.y
        L2 = dx * dx + dy * dy
        for o in self.obst:
            u = max(0, min(1, ((o["x"] - self.x) * dx + (o["y"] - self.y) * dy) / L2))
            if math.hypot(o["x"] - (self.x + u * dx), o["y"] - (self.y + u * dy)) < o["r"]:
                return False
        return True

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
        conf = min(1.0, 1.5 / (1 + dist))
        if calling and conf > 0.25:                                                     # "help"
            cues.append(Cue("help", ang + g(0, self.sigma), conf))
        blast = self.t == self.BLAST_T
        level = "very_loud" if blast else "talking" if calling else "quiet"
        rng_cm, small = None, True                                                      # range sensor
        for o in self.obst:                       # "will my body hit this if I keep walking straight?"
            dx, dy = o["x"] - self.x, o["y"] - self.y
            ahead = dx * math.cos(self.th) + dy * math.sin(self.th)
            side = abs(-dx * math.sin(self.th) + dy * math.cos(self.th))
            if 0 < ahead < o["r"] + 0.6 and side < o["r"] + 0.08 + 0.02:
                d_cm = max(0.0, ahead - o["r"]) * 100
                if rng_cm is None or d_cm < rng_cm:
                    rng_cm, small = d_cm, o["small"]
        return Senses(cues, light, level, blast, rng_cm, small)

    def step(self, a):
        self.t += 1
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
            return
        if a["tool"]:
            tgt = min(self.obst, key=lambda o: math.hypot(o["x"] - self.x, o["y"] - self.y), default=None)
            if tgt is not None and math.hypot(tgt["x"] - self.x, tgt["y"] - self.y) - tgt["r"] < 0.2:
                self.busy, self.pend = 3, (tgt, a["tool"])
            return
        self.th += a["turn"]
        nx, ny = self.x + a["speed"] * self.STEP * math.cos(self.th), self.y + a["speed"] * self.STEP * math.sin(self.th)
        if any(math.hypot(o["x"] - nx, o["y"] - ny) < o["r"] + 0.08 for o in self.obst):
            self.bumps += 1
            return
        self.x, self.y = max(-0.2, min(4.0, nx)), max(-1.5, min(1.5, ny))

    def done(self):
        return self._dist() < 0.25


def run_cave(seed, mode, tools=True, trace=False, audio_sigma=0.35, hidden=True):
    w, b = Cave(seed, audio_sigma, hidden), Brain(mode, tools)
    while w.t < w.MAXT and not w.done():
        s = w.senses()
        a = b.decide(s)
        if trace and w.t % 20 == 0:
            ks = ",".join(sorted({c.kind for c in s.cues})) or "-"
            act = a["tool"] or ("retreat" if a["speed"] < 0 else "walk" if a["speed"] > 0.5 else "search/slow")
            print(f"t={w.t:3d} pos=({w.x:4.2f},{w.y:5.2f}) {s.light:6s} lamp={'on ' if a['lamp'] else 'off'} "
                  f"cues=[{ks:15s}] sound={s.sound_level:9s} range={s.range_cm if s.range_cm is None else round(s.range_cm)} -> {act}")
        w.step(a)
    return w.done(), w.t, w.cleared, w.bumps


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

    grid = rng.normal(20, 0.3, (8, 8))
    grid[3:5, 1:3] = 33
    c = thermal_cue(grid)
    res.append(ok("thermal: warm blob on the left -> bearing left (+)", c is not None and c.bearing > 0))
    res.append(ok("thermal: cold room -> nothing", thermal_cue(rng.normal(20, 0.3, (8, 8))) is None))
    res.append(ok("obstacle: 8 cm blocked, 40 cm clear", obstacle_cue(8) and not obstacle_cue(40) and not obstacle_cue(None)))
    print(f"\n{sum(res)}/{len(res)} checks passed")
    return all(res)


def evaluate(n=100):
    rows = [("all three (full)", "full", True), ("camera waving only", "vision", True), ("microphone only", "audio", True),
            ("thermal only", "thermal", True), ("camera + microphone", "vision+audio", True),
            ("full, but no claw (push only)", "full", False)]
    for title, hidden in (("A. person HIDDEN behind two boulders (rocks block camera and heat, not sound)", True),
                          ("B. person in OPEN VIEW (boulders off to the side), but dark past 1.2 m", False)):
        print(f"\n{title}\n   {n} random caves per row; blast at step 60; person calls and waves on a cycle")
        print(f"{'sensors used':<30}{'reached person':>15}{'mean steps':>12}{'bumps/run':>11}{'obstacles cleared/run':>23}")
        for label, mode, tools in rows:
            R = [run_cave(s, mode, tools, hidden=hidden) for s in range(n)]
            ok = [r for r in R if r[0]]
            print(f"{label:<30}{100*len(ok)/n:14.0f}%{(np.mean([r[1] for r in ok]) if ok else float('nan')):12.0f}"
                  f"{np.mean([r[3] for r in R]):11.1f}{np.mean([r[2] for r in R]):23.2f}")
    print("\nC. scenario A again, but the microphone judges direction badly (bearing error 3x larger):")
    for label, mode in (("microphone only", "audio"), ("all three (full)", "full")):
        R = [run_cave(s, mode, True, audio_sigma=1.05) for s in range(n)]
        print(f"  {label:<28}{100*sum(r[0] for r in R)/n:6.0f}% reached")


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
