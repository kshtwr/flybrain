"""Perception: raw sensor data -> cues (a bearing and a confidence).

Conventional signal processing, not fly circuits: the fly brain does the steering (brain.py).

    light_level()   camera brightness   -> dark / dim / bright
    WaveDetector    camera frames       -> a person waving (motion that keeps reversing)
    SoundAnalyzer   microphone samples  -> quiet / talking / loud / very_loud, and blasts
    voice_like()    microphone samples  -> is a human voice present? (NOT word recognition)
    thermal_cue()   thermal camera grid -> bearing of a warm body
    obstacle_cue()  range sensor        -> something in the way

On the robot only the camera ones are used (the dog has no microphone, thermal camera or range
sensor); the simulator uses all of them.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


def wrap(a: float) -> float:
    """Wrap an angle to -pi..pi."""
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Cue:
    kind: str  # 'help' | 'wave' | 'warm' | 'see'
    bearing: float  # radians relative to where the robot faces; + = to the left
    conf: float  # 0..1


def light_level(gray, dark: float = 40, dim: float = 90) -> tuple[str, float]:
    """gray: camera image, 0-255. Returns ('dark'|'dim'|'bright', mean brightness)."""
    m = float(np.mean(gray))
    return ("dark" if m < dark else "dim" if m < dim else "bright"), m


class WaveDetector:
    """Waving = motion whose horizontal direction keeps reversing. Walking past, or camera
    noise, does not reverse, so it is ignored. Feed it one grayscale frame per tick (~10 Hz).

    On a walking robot the whole picture moves with every step; ``max_area`` ignores frames in
    which most of the picture changed (the camera moved, not a hand)."""

    def __init__(
        self,
        fov_deg: float = 60,
        history: int = 16,
        min_reversals: int = 3,
        min_area: float = 0.01,
        max_area: float = 0.5,
        thresh: float = 25,
    ):
        self.fov, self.min_rev = math.radians(fov_deg), min_reversals
        self.min_area, self.max_area, self.thresh = min_area, max_area, thresh
        self.prev: np.ndarray | None = None
        self.xs: deque = deque(maxlen=history)
        self.motion = 0.0  # share of the picture that changed in the last frame

    def reset(self) -> None:
        self.prev = None
        self.xs.clear()

    def update(self, gray) -> Cue | None:
        g = np.asarray(gray, dtype=np.float32)
        if self.prev is None or self.prev.shape != g.shape:
            self.prev = g
            return None
        mask = np.abs(g - self.prev) > self.thresh
        self.prev = g
        self.motion = float(mask.mean())
        if self.motion < self.min_area or self.motion > self.max_area:
            self.xs.append(None)
            return None
        cx = np.nonzero(mask)[1].mean() / g.shape[1]  # 0 = left edge, 1 = right edge
        self.xs.append(cx)
        seq = [v for v in self.xs if v is not None]
        if len(seq) < 6:
            return None
        v = np.diff(seq)
        v = v[np.abs(v) > 0.01]  # ignore jitter
        if len(v) < 2:
            return None
        reversals = int(np.sum(np.sign(v[1:]) != np.sign(v[:-1])))
        if reversals >= self.min_rev:
            return Cue("wave", (0.5 - cx) * self.fov, min(1.0, reversals / 6))
        return None


class SoundAnalyzer:
    """Loudness levels in dBFS (0 dB = loudest the mic can record). Tune on YOUR mic."""

    LEVELS: tuple[tuple[str, float], ...] = (
        ("quiet", -50),
        ("talking", -30),
        ("loud", -15),
    )  # above the last: very_loud

    def __init__(self):
        self.baseline: float | None = None

    def analyze(self, samples) -> tuple[str, float, bool]:
        """samples: float array in -1..1. Returns (level name, dB, blast?)."""
        db = 20 * math.log10(float(np.sqrt(np.mean(np.square(samples)))) + 1e-9)
        jump = 0.0 if self.baseline is None else db - self.baseline
        blast = db > -15 or (jump >= 25 and db > -25)  # very loud, or a sudden jump to loud
        if not blast:  # only learn the background from non-blasts
            self.baseline = db if self.baseline is None else 0.95 * self.baseline + 0.05 * db
        level = "very_loud"
        for name, top in self.LEVELS:
            if db < top:
                level = name
                break
        return level, db, blast


def voice_like(samples, sr=16000, min_db=-50, band=(300, 3400), min_frac=0.6) -> bool:
    """Is most of the sound energy in the human speech band? (Says a voice is plausible;
    it does NOT recognise the word 'help'.)"""
    samples = np.asarray(samples, dtype=np.float64)
    db = 20 * math.log10(float(np.sqrt(np.mean(np.square(samples)))) + 1e-9)
    if db < min_db:
        return False
    spec = np.abs(np.fft.rfft(samples * np.hanning(len(samples)))) ** 2
    f = np.fft.rfftfreq(len(samples), 1 / sr)
    in_band = spec[(f >= band[0]) & (f <= band[1])].sum()
    return float(in_band / (spec.sum() + 1e-12)) >= min_frac


def thermal_cue(grid, fov_deg=60, delta=4.0, min_pixels=2) -> Cue | None:
    """grid: HxW temperatures in deg C (e.g. an 8x8 AMG8833). Finds pixels clearly warmer than
    the room. Add a plausibility check (28-38 C) if sunlit rocks or lamps fool it."""
    grid = np.asarray(grid, dtype=np.float64)
    amb = float(np.median(grid))
    hot = grid > amb + delta
    if hot.sum() < min_pixels:
        return None
    cx = (np.nonzero(hot)[1].mean() + 0.5) / grid.shape[1]
    conf = min(1.0, float(grid[hot].mean() - amb) / 10)
    return Cue("warm", (0.5 - cx) * math.radians(fov_deg), conf)


def obstacle_cue(range_cm: float | None, stop_cm: float = 12) -> bool:
    """Range sensor reading in cm (None = nothing seen). True = blocked."""
    return range_cm is not None and range_cm < stop_cm


# ---------------------------------------------------------------- hearing and smell
# Sensor models from demos/disaster-navigation (sim.py), adapted to the cave.


def stereo_cue(left: float, right: float, min_level: float = 0.02) -> Cue | None:
    """Two ears: the louder side gives the direction. ``left``, ``right``: levels 0..1.

    The ear model is ``left = level * (1 + sin(bearing)) / 2`` (and ``1 - sin`` on the right),
    so ``sin(bearing) = (left - right) / (left + right)``. Like two ears with no head shadow, it
    cannot tell front from back: a call from behind reads as the mirror bearing in front."""
    total = left + right
    if total < min_level:
        return None
    s = max(-1.0, min(1.0, (left - right) / total))
    return Cue("help", math.asin(s), min(1.0, 3.0 * total))


class Trend:
    """Is a smell getting stronger? Compares the mean of the last ``n`` readings with the mean
    of the ``n`` before them. One nose gives a strength, not a direction, so a direction comes
    from moving and noticing the change (as fly larvae do)."""

    def __init__(self, n: int = 4):
        self.n = n
        self.values: deque = deque(maxlen=2 * n)

    def reset(self) -> None:
        self.values.clear()

    def add(self, value: float) -> float | None:
        """Returns the change (new mean - old mean), or None until there are enough readings."""
        self.values.append(value)
        if len(self.values) < 2 * self.n:
            return None
        v = list(self.values)
        return float(np.mean(v[self.n :]) - np.mean(v[: self.n]))
