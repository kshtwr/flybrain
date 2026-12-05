import json
import threading
import time
from math import pi
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from disaster_navigation.board import BoardPolicy
from disaster_navigation.mission import RescueMission, run_motion
from disaster_navigation.policy import evaluate
from disaster_navigation.rescue_policy import connectome, proportional
from disaster_navigation.sim import CAMERA_COURSE, FLOORS, NavigationEnv


def test_detection_anchors_one_meter_target_and_dropout_preserves_odor():
    mission = RescueMission(lambda: lambda _: "forward", stride_m=0.036, clearance_m=0.1)
    mission.trigger()
    mission.update_heading(10)
    mission.camera(0, 2)
    mission.acquire(2.1)
    assert mission.target == (7.5, 2.5)
    assert mission.state == "running"
    mission.yaw_zero = 10
    mission.update_heading(-80)
    assert mission.pose[2] == pytest.approx(pi / 2)
    mission.camera(None, 2.2)
    observation = mission.observe(2.3)
    assert not observation["target_visible"] and observation["odor"] > 0
    assert mission.decide(2.3) == "forward"
    mission.translated("forward", pi / 2)
    assert mission.pose[:2] == pytest.approx((2.5, 2.68))
    assert mission.target == (7.5, 2.5)
    assert mission.decide(2.8) == "wait"
    assert mission.state == "stopped"


def test_forward_guard_blocks_wall_for_measured_clearance():
    mission = RescueMission(lambda: lambda _: "forward", stride_m=0.18, clearance_m=0.12)
    mission.trigger()
    mission.update_heading(0)
    mission.camera(0, 1)
    mission.acquire(1)
    mission.pose = (4.1, 2.5, 0)
    assert not mission.clear_path("forward")
    assert mission.decide(1) == "wait"
    assert mission.blocked == 1


def test_motion_is_stopped_when_sensor_is_lost():
    commands = []

    class Bot:
        def skill(self, name, **_kwargs):
            commands.append(name)
            return True

    samples = iter([0, None])
    with pytest.raises(RuntimeError, match="sensor feed stale"):
        run_motion(Bot(), "forward", 0, walk_seconds=0.2, sample=lambda: next(samples))
    assert commands == ["wkF", "up"]


def test_board_protocol_handles_fragmented_bluetooth_response():
    class Bot:
        def add_rx_listener(self, listener):
            self.listener = listener

        def send(self, data, **_kwargs):
            if data == b"XPNr~":
                self.listener(b"@FR re", 0)
                self.listener(b"set;", 0)
            else:
                assert data == b"XPN13c3c193c3c320b4~"
                self.listener(b"@FP 7 -; @FR 0 L;@FR help;@FR 1", 0)
                self.listener(b" R;", 0)

    board = BoardPolicy(Bot())
    board.reset()
    assert board({"ranges": [6, 6, 2.5, 6, 6], "odor": 0.5, "target_bearing_deg": 0}) == "right"
    assert board.help_requested.is_set()


@pytest.mark.parametrize("factory", [connectome, proportional])
def test_camera_rescue_references_finish_with_and_without_simulated_camera_dropouts(factory):
    course = {CAMERA_COURSE: FLOORS[CAMERA_COURSE]}
    assert NavigationEnv(CAMERA_COURSE, 0).observe()["target_bearing_deg"] == 0
    results = evaluate(factory, course, seeds=[0, 1, 2], disabled=[])
    assert all(run["success"] and run["collisions"] == 0 for run in results)


def test_robot_runner_uses_the_board_action_and_refuses_nonlocal_commands(monkeypatch):
    from disaster_navigation import robot_run

    class FakeBittle:
        connected = False

        def __init__(self, *_args, **_kwargs):
            self.listeners = []
            self.commands = []

        def connect(self):
            self.connected = True

        def close(self):
            self.connected = False

        def add_rx_listener(self, listener):
            self.listeners.append(listener)

        def send(self, data, **_kwargs):
            if data == b"XPNr~":
                reply = b"@FR reset;"
            elif data.startswith(b"XPN"):
                reply = b"@FR " + data[3:4] + b" F;"
            else:
                return []
            for listener in self.listeners:
                listener(reply, time.monotonic())
            return []

        def skill(self, name, **_kwargs):
            self.commands.append(name)
            return True

        def __getattr__(self, name):
            if name in ("set_joint", "poll_imu", "stop_poll_imu", "rest"):
                return lambda *_args, **_kwargs: None
            raise AttributeError(name)

        @property
        def latest_sample(self):
            return SimpleNamespace(t=time.monotonic(), yaw_deg=0)

    fake = FakeBittle()
    monkeypatch.setattr(robot_run, "Bittle", lambda *_args, **_kwargs: fake)
    monkeypatch.setattr(robot_run, "open_transport", lambda **_kwargs: None)
    signals = {}
    monkeypatch.setattr(robot_run.signal, "signal", signals.__setitem__)
    ready = threading.Event()
    urls = []

    def record_ready(url):
        urls.append(url)
        ready.set()

    monkeypatch.setattr(robot_run.status, "ready", record_ready)
    args = SimpleNamespace(
        port=None,
        ble="fake",
        yaw_sign=-1,
        policy="",
        stride_m=0.036,
        clearance_m=0.1,
        camera_fov=60,
        external_camera=True,
        help_token="",
        http_port=0,
        no_open=True,
        walk_seconds=0.11,
    )
    result = []
    thread = threading.Thread(
        target=lambda: result.append(robot_run.run_robot(args, b"test")), daemon=True
    )
    thread.start()

    def post(url, command, headers=None):
        request = Request(
            url + "api/command",
            json.dumps(command).encode(),
            {"Content-Type": "application/json", **(headers or {})},
        )
        with urlopen(request, timeout=2) as response:
            return json.load(response)

    try:
        assert ready.wait(3)
        url = urls[0]
        assert fake.commands == ["up"]
        with pytest.raises(HTTPError, match="403"):
            post(url, {"action": "help"}, {"Origin": "https://example.com"})
        assert post(url, {"action": "target_detection", "bearing_deg": 0})["ok"]
        for listener in fake.listeners:
            listener(b"@FR help;", time.monotonic())
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            with urlopen(url + "api/state", timeout=2) as response:
                frame = json.load(response)
            if frame["pose"][0] > 2.5:
                break
            time.sleep(0.025)
        assert frame["target"] == [7.5, 2.5]
        assert frame["pose"][0] > 2.5
        assert fake.commands[:3] == ["up", "wkF", "up"]
        assert post(url, {"action": "halt"})["ok"]
    finally:
        stop = signals.get(robot_run.signal.SIGTERM)
        if stop:
            stop()
        thread.join(4)
    assert result == [0]
