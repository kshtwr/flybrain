"""Tests on the simulator and on synthetic sensor data: no robot, no camera."""

import io
import json
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from cave_rescue.brain import Brain, Senses
from cave_rescue.camera import FrameParser
from cave_rescue.cli import main
from cave_rescue.flydeck import SPEC
from cave_rescue.gaits import Legs, LookAndTurn, choose_gait
from cave_rescue.perception import (
    Cue,
    SoundAnalyzer,
    Trend,
    WaveDetector,
    light_level,
    obstacle_cue,
    stereo_cue,
    thermal_cue,
    voice_like,
)
from cave_rescue.sim import Cave, run_cave

RNG = np.random.default_rng(0)


def test_spec_is_valid():
    SPEC.validate()
    argv = SPEC.argv("mock", {}, 0)
    assert argv[0] == "--mock"
    assert "--senses" in argv  # simulator-only settings go to the simulator only
    assert "--senses" not in SPEC.argv("ble", {}, 0, robot="BittleC0_SSP", space_confirmed=True)


# ---------------------------------------------------------------- perception (was --selftest)
def frames(xs):
    for x in xs:
        f = RNG.normal(60, 3, (64, 64))
        f[26:38, int(x) : int(x) + 12] = 230
        yield f


def first_cue(detector, frame_iter):
    cue = None
    for f in frame_iter:
        cue = detector.update(f) or cue
    return cue


def test_light_levels():
    assert light_level(np.full((48, 64), 10))[0] == "dark"
    assert light_level(np.full((48, 64), 200))[0] == "bright"


def test_waving_is_seen_and_walking_past_or_noise_is_not():
    assert first_cue(WaveDetector(), frames(30 + 15 * np.sin(np.arange(30) * 1.3))) is not None
    assert first_cue(WaveDetector(), frames(np.linspace(2, 48, 30))) is None
    noise = (RNG.normal(60, 3, (64, 64)) for _ in range(30))
    assert first_cue(WaveDetector(), noise) is None


def test_waving_on_the_left_has_a_left_bearing():
    cue = first_cue(WaveDetector(), frames(8 + 6 * np.sin(np.arange(30) * 1.3)))
    assert cue is not None and cue.bearing > 0  # + = left


def test_whole_picture_moving_is_not_a_wave():
    flashes = (np.full((64, 64), 40 if i % 2 else 200, float) for i in range(30))
    assert first_cue(WaveDetector(), flashes) is None


def test_sound():
    t = np.arange(8000) / 16000

    def tone(amp, f):
        return amp * np.sin(2 * np.pi * f * t)

    sa = SoundAnalyzer()
    names = [sa.analyze(tone(amp, 1000))[0] for amp in (0.001, 0.02, 0.1, 0.6)]
    assert names == ["quiet", "talking", "loud", "very_loud"]
    sa = SoundAnalyzer()
    for _ in range(10):
        sa.analyze(tone(0.0005, 1000))
    assert not sa.analyze(tone(0.02, 1000))[2]  # someone starting to talk: no blast
    assert sa.analyze(tone(0.6, 1000))[2]  # a sudden bang: blast
    assert voice_like(tone(0.05, 1000))
    assert not voice_like(tone(0.05, 50))
    assert not voice_like(RNG.normal(0, 0.05, 8000))


def test_thermal_and_obstacle():
    grid = RNG.normal(20, 0.3, (8, 8))
    grid[3:5, 1:3] = 33
    c = thermal_cue(grid)
    assert c is not None and c.bearing > 0
    assert thermal_cue(RNG.normal(20, 0.3, (8, 8))) is None
    assert obstacle_cue(8) and not obstacle_cue(40) and not obstacle_cue(None)


def test_two_ears_give_the_side_of_the_call():
    left = stereo_cue(0.3, 0.1)
    assert left is not None and left.kind == "help" and left.bearing > 0  # louder left: left
    assert stereo_cue(0.1, 0.3).bearing < 0
    assert abs(stereo_cue(0.2, 0.2).bearing) < 1e-9  # equal: straight ahead (or behind)
    assert stereo_cue(0.005, 0.005) is None  # between calls


def test_trend():
    t = Trend(n=2)
    assert [t.add(v) for v in (0.1, 0.1, 0.2)] == [None, None, None]
    assert t.add(0.3) > 0 and t.add(0.0) < 0


# ---------------------------------------------------------------- brain and gaits
def test_brain_turns_toward_the_cue_and_backs_away_from_a_blast():
    b = Brain("vision")
    turns = [b.decide(Senses(cues=[Cue("wave", math.radians(20), 0.9)]))["turn"] for _ in range(5)]
    assert turns[-1] > 0 and b.state == "approach"
    assert b.last_out.dna02_left > b.last_out.dna02_right  # left DNa02 drives a left turn
    assert b.decide(Senses(blast=True))["speed"] < 0 and b.state == "retreat"


def test_brain_bends_away_from_gas_and_sniffs_toward_the_scent():
    b = Brain("full")
    b.mem = (0.0, 0)  # the person is straight ahead
    for _ in range(5):
        b.decide(Senses(hazard=(0.05, 0.30)))  # gas stronger on the right
    assert b.detour > 0.3 and b.state == "detour"  # bends left (+)
    assert b.decide(Senses(hazard=(0.7, 0.7)))["speed"] < 0  # too much gas: backs out
    b = Brain("smell")
    turns = [b.decide(Senses(odor=(0.42, 0.40)))["turn"] for _ in range(3)]
    assert b.state == "sniff" and turns[-1] > 0  # scent stronger on the left: turns left


def test_gaits():
    assert choose_gait({"turn": 0.0, "speed": -0.8, "tool": None}) == "bkF"
    assert choose_gait({"turn": 0.0, "speed": 0.0, "tool": "grab"}) == "up"
    assert choose_gait({"turn": 0.2, "speed": 0.3, "tool": None}) == "vtL"  # 115 deg/s
    assert choose_gait({"turn": -0.06, "speed": 1.0, "tool": None}) == "wkR"  # 34 deg/s
    assert choose_gait({"turn": 0.0, "speed": 1.0, "tool": None}) == "wkF"
    assert choose_gait({"turn": 0.0, "speed": 0.3, "tool": None}) == "crF"


def test_legs_wait_for_a_step_cycle_but_not_to_stop():
    sent = []

    class Bot:
        def skill(self, name, wait):
            sent.append(name)

    legs = Legs(Bot(), min_gait_s=1.0, turn_sign=-1)
    legs.want("wkL", 10.0)
    legs.want("wkF", 10.5)  # too soon
    legs.want("bkF", 10.6)  # retreat: at once
    assert sent == ["wkR", "bkF"]


def test_look_and_turn():
    look = LookAndTurn(look_s=3, turn_s=1.5)
    assert look.gait(0.0, 1) == "up" and look.gait(2.9, 1) == "up"
    assert look.gait(3.5, 1) == "vtL" and look.gait(3.5, -1) == "vtR"
    assert look.gait(4.6, 1) == "up"


# ---------------------------------------------------------------- the simulated cave
@pytest.mark.parametrize("hidden", [False, True])
def test_the_fly_circuit_finds_the_person(hidden):
    assert all(run_cave(s, "full", True, "connectome", hidden=hidden)[0] for s in range(5))


def test_shuffled_wiring_does_not():
    # with sight and hearing, which the circuit steers by (following a scent is plain code)
    assert not any(
        run_cave(s, "vision+hearing", True, "rewired", hidden=False)[0] for s in range(5)
    )


def test_smell_flows_around_boulders():
    c = Cave(0, hazard=False)
    o = c.obst[0]
    behind = (o["x"] - o["r"] - 0.05, o["y"])  # just in front of a boulder, person beyond it
    beside = (o["x"] - o["r"] - 0.05, o["y"] + 0.5)
    straight_behind = math.hypot(c.person[0] - behind[0], c.person[1] - behind[1])
    walk = -3.0 * math.log(c._sample(c.odor_field, *behind))
    assert walk > straight_behind  # the scent goes round the rock, so it is weaker there
    assert c._sample(c.odor_field, *beside) > 0


@pytest.mark.parametrize("mode", ["hearing", "smell", "hearing+smell"])
def test_hearing_and_smell_each_find_the_person(mode):
    assert all(run_cave(s, mode, True, "connectome")[0] for s in range(4))


def test_hazard_smell_cuts_the_gas_dose():
    seeds = range(8)
    off = [run_cave(s, "full-no-hazard") for s in seeds]
    on = [run_cave(s, "full") for s in seeds]
    assert all(r[0] for r in on)
    assert np.mean([r[4] for r in on]) < 0.3 * np.mean([r[4] for r in off])


def test_runs_on_the_simulator():
    assert main(["--mock", "--http-port", "0", "--duration", "3"]) == 0


def test_reports_ready_to_flydeck():
    env = dict(os.environ, FLYDECK_STATUS="1")
    out = subprocess.run(
        [sys.executable, "-m", "cave_rescue.cli", "--mock", "--http-port", "0", "--duration", "2"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=True,
    ).stdout
    events = [json.loads(ln[8:])["event"] for ln in out.splitlines() if ln.startswith("FLYDECK ")]
    assert events[:2] == ["state", "ready"]


# ---------------------------------------------------------------- the camera path
def jpeg_of(gray: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(gray.astype(np.uint8)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def test_frame_parser_handles_split_frames_messages_and_junk():
    j = jpeg_of(np.full((24, 32), 128))
    stream = b"garbage\n# cave_cam ready\n" + b"FRAME %d\n" % len(j) + j + b"FRAME 5\nabcde"
    p, got = FrameParser(), []
    for i in range(0, len(stream), 7):  # arrives in small pieces
        got += p.feed(stream[i : i + 7])
    assert got == [j]  # the 5-byte "frame" is not a JPEG
    assert p.messages == ["# cave_cam ready"]


class FakeCamera:
    """A hand waving on the left of the picture, 10 frames a second."""

    port = "fake"

    def __init__(self):
        self.frames, self.error, self.jpeg, self.t = 0, None, None, 0.0
        self._stop = threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        i = 0
        while not self._stop.wait(0.1):
            f = RNG.normal(150, 3, (120, 160)).clip(0, 255)
            x = int(30 + 12 * math.sin(i * 1.3))
            f[40:80, x : x + 14] = 250
            self.jpeg, self.t = jpeg_of(f), time.monotonic()
            self.frames += 1
            i += 1

    def latest(self):
        return self.jpeg, self.t

    def stop(self):
        self._stop.set()


def test_camera_path_sees_the_wave_and_drives_the_robot():
    from flybrain_edge.bittle import Bittle, MockBittle, MockTransport

    mock = MockBittle()
    bot = Bittle(MockTransport(mock))
    skills = []
    real_skill = bot.skill
    bot.skill = lambda name, **kw: (skills.append(name), real_skill(name, **kw))[1]
    argv = ["--port", "fake", "--i-have-space", "--http-port", "0", "--duration", "5"]
    assert main(argv + ["--warmup-s", "0"], camera=FakeCamera(), bot=bot) == 0
    turns = [s for s in skills if s in ("vtL", "wkL", "vtR", "wkR")]
    assert turns and turns[0] in ("vtL", "wkL"), skills  # the hand is on the left


def test_robot_without_a_camera_says_so(monkeypatch):
    monkeypatch.setattr("cave_rescue.camera.find_camera_port", lambda skip=(): None)
    assert main(["--port", "/dev/null-robot", "--http-port", "0"]) == 4


def test_frame_parser_reads_camera_test_framing():
    """firmware/xiao-esp32s3/camera_test sends FRM! + uint32 length; cave_cam sends FRAME n."""
    import struct

    from cave_rescue.camera import FrameParser

    jpeg = b"\xff\xd8" + b"x" * 50 + b"\xff\xd9"
    data = (
        b"# hello\n"
        + b"FRM!"
        + struct.pack("<I", len(jpeg))
        + jpeg
        + b"FRAME %d\n" % len(jpeg)
        + jpeg
        + b"FRM!"
        + struct.pack("<I", len(jpeg))
        + jpeg
    )
    p, out = FrameParser(), []
    for i in range(0, len(data), 5):  # arrives in small pieces
        out += p.feed(data[i : i + 5])
    assert out == [jpeg, jpeg, jpeg]
    assert p.messages == ["# hello"]


def test_see_cue_steers_like_wave():
    """The YOLO-World 'see' cue counts as vision: a target 20 deg left turns the dog left."""
    b = Brain("vision", tools=False)
    turns = [b.decide(Senses(cues=[Cue("see", math.radians(20), 0.6)]))["turn"] for _ in range(5)]
    assert b.state == "approach"
    assert turns[-1] > 0


def test_blind_follow_keeps_going_to_the_remembered_target():
    """Camera down (blind): the remembered target is followed for 8 s, not 3; seeing nothing
    with a working camera still forgets it after 3 s."""
    for blind, ticks, expect in (
        (False, 40, "search"),
        (True, 40, "approach"),
        (True, 90, "search"),
    ):
        b = Brain("vision", tools=False)
        b.decide(Senses(cues=[Cue("see", math.radians(10), 0.8)]), heading=0.0)
        for _ in range(ticks):
            b.decide(Senses(blind=blind), heading=0.0)
        assert b.state == expect, (blind, ticks)


def test_blind_follow_corrects_for_its_own_turning():
    """Seen 30 deg left; after the robot has turned 30 deg left the target is straight ahead."""
    b = Brain("vision", tools=False)
    b.decide(Senses(cues=[Cue("see", math.radians(30), 0.8)]), heading=0.0)
    b.decide(Senses(blind=True), heading=math.radians(30))
    assert abs(b.target_bearing()) < 1e-6


def test_heading_step_follows_the_gait():
    from cave_rescue.gaits import heading_step

    assert heading_step("vtL", 1.0) > 0 > heading_step("vtR", 1.0)
    assert heading_step("wkF", 1.0) == 0
