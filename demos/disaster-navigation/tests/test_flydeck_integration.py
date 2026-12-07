import json
import re
import time
import wave
from base64 import b64decode
from io import BytesIO
from urllib.request import Request, urlopen

from flydeck.hub import Hub, HubServer
from flydeck.settings import Settings


def get(url):
    with urlopen(url, timeout=4) as response:
        return response.read()


def post(url, **payload):
    request = Request(
        url, json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=4) as response:
        return json.load(response)


def wait_for_run(url, condition):
    deadline = time.monotonic() + 12
    while True:
        run = json.loads(get(url + "api/state"))["run"]
        if condition(run) or time.monotonic() >= deadline:
            return run
        time.sleep(0.05)


def test_flydeck_launches_and_stops_dashboard(tmp_path):
    hub = Hub(settings=Settings(tmp_path / "flydeck.json"), stop_timeout_s=3)
    server = HubServer(hub, port=0).start()
    try:
        reference = "disaster_navigation.policy:example_policy"
        result = post(
            server.url + "api/start",
            demo="disaster-navigation",
            simulator=True,
            options={"policy": reference},
        )
        assert result["ok"], result
        run = wait_for_run(server.url, lambda run: run["ready"] or not run["active"])
        assert run["ready"], run
        url = run["url"]
        page = get(url)
        assert b"Enable speaker audio" in page
        assert b"Show hazard plume" in page
        payload = re.search(rb"atob\('([A-Za-z0-9+/=]+)'\)", page)
        assert payload is not None
        with wave.open(BytesIO(b64decode(payload[1]))) as clip:
            assert clip.getnchannels() == 1
            assert clip.getnframes() / clip.getframerate() == 0.4
            assert any(clip.readframes(clip.getnframes()))
        hazard = json.loads(get(url + "api/state"))
        assert hazard["layout"] == "Hazard detour" and hazard["hazard_field"]
        assert hazard["policy"] == reference
        assert post(url + "api/command", action="step", move="policy")["ok"]
        assert json.loads(get(url + "api/state"))["pose"] != hazard["pose"]
        assert post(url + "api/command", action="sensor", name="hazard_smell", enabled=False)["ok"]
        hazard = json.loads(get(url + "api/state"))
        assert "hazard_smell" not in hazard["sensors"] and "smell" in hazard["sensors"]
        assert post(url + "api/command", action="reset", layout="Nav2 training arena", seed=7)["ok"]
        state = json.loads(get(url + "api/state"))
        assert state["layout"] == "Nav2 training arena" and state["seed"] == 7
        assert post(url + "api/command", action="step", move="forward")["ok"]
        assert post(url + "api/command", action="sensor", name="smell", enabled=False)["ok"]
        changed = json.loads(get(url + "api/state"))
        assert changed["pose"] != state["pose"]
        assert changed["observation"]["odor"] == 0
        assert post(server.url + "api/stop")["ok"]
        run = wait_for_run(server.url, lambda run: not run["active"])
        assert run["state"] == "stopped", run

        result = post(
            server.url + "api/start",
            demo="disaster-navigation",
            simulator=True,
            options={"live_preview": True, "policy": ""},
        )
        assert result["ok"], result
        run = wait_for_run(server.url, lambda run: run["ready"] or not run["active"])
        assert run["ready"], run
        url = run["url"]
        assert json.loads(get(url + "api/state"))["live_status"] == "waiting"
        sample = post(
            url + "api/command", action="live_sample", pose=[7.5, 3.5, 0], left=0.2, right=0.7
        )
        assert sample["live_status"] == "ready"
        assert sample["observation"]["ranges"][2] == 0.5
        assert not post(url + "api/command", action="step", move="forward")["ok"]
        assert post(server.url + "api/stop")["ok"]
    finally:
        hub.shutdown(timeout=5)
        server.stop()
