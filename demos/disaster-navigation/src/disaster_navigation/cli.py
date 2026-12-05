"""Serve the simulator through the Flydeck dashboard protocol."""

import argparse
import json
import signal
import webbrowser
from base64 import b64encode
from importlib.resources import files
from pathlib import Path
from threading import Event, Lock
from time import monotonic

from flybrain_demo_api import status
from flybrain_demo_api.web import DashboardServer, FrameHub

from .live import LivePreview
from .policy import EXAMPLE_POLICY, choose_action, evaluate, load_factory, make_policy
from .sim import FINAL_COURSE, FLOORS, MAX_STEPS, SENSORS, NavigationEnv


def dashboard_page():
    static = files(__package__).joinpath("static")
    page = static.joinpath("index.html").read_bytes()
    return page.replace(b"__HELP_CALL_WAV__", b64encode(static.joinpath("help.wav").read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--mock", action="store_true", help="run the simulator")
    transport.add_argument(
        "--ble", nargs="?", const="", help="connect to the Bittle over Bluetooth"
    )
    transport.add_argument("--port", help="connect to the Bittle over USB")
    parser.add_argument("--http-port", type=int, default=0)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--floor", type=Path, help="load a custom text occupancy grid")
    parser.add_argument("--policy", default="", help="local policy factory as module:factory")
    parser.add_argument(
        "--evaluate", action="store_true", help="evaluate headlessly and print JSON"
    )
    parser.add_argument("--layout", help="initial course, or the only course to evaluate")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="episode seeds")
    parser.add_argument("--disable-sensor", action="append", choices=SENSORS, default=[])
    parser.add_argument(
        "--live-preview", action="store_true", help="display external pose and audio"
    )
    parser.add_argument("--i-have-space", action="store_true")
    parser.add_argument("--stride-m", type=float, default=0)
    parser.add_argument("--clearance-m", type=float, default=0)
    parser.add_argument("--walk-seconds", type=float, default=0)
    parser.add_argument("--camera-fov", type=float, default=60)
    parser.add_argument("--yaw-sign", type=int, choices=(-1, 1), default=-1)
    parser.add_argument("--help-token", default="")
    parser.add_argument("--external-camera", action="store_true")
    args = parser.parse_args()
    if args.ble is not None or args.port:
        if args.evaluate or args.live_preview or args.floor or args.layout or args.disable_sensor:
            parser.error("The real robot uses the fixed Camera rescue course.")
        if not args.i_have_space or not 0 < args.walk_seconds <= 0.5:
            parser.error(
                "Robot mode requires --i-have-space and a calibrated --walk-seconds up to 0.5."
            )
        try:
            from .robot_run import run_robot

            return run_robot(args, dashboard_page())
        except (OSError, TypeError, ValueError) as exc:
            status.failed(str(exc))
            parser.error(str(exc))
    layouts = dict(FLOORS)
    try:
        if args.live_preview and (
            args.evaluate
            or args.policy
            or args.floor
            or args.layout not in (None, FINAL_COURSE)
            or args.disable_sensor
        ):
            raise ValueError(
                "Live preview uses the Final demo course with external pose and audio."
            )
        if args.floor:
            layouts["Imported floor"] = args.floor.read_text(encoding="utf-8").splitlines()
        if args.layout is not None and args.layout not in layouts:
            raise ValueError(f"Choose a course from: {', '.join(layouts)}")
        reference = args.policy.strip() or (EXAMPLE_POLICY if args.evaluate else "")
        factory = load_factory(reference) if reference else None
        if args.evaluate:
            selected = {args.layout: layouts[args.layout]} if args.layout else layouts
            episodes = evaluate(factory, selected, args.seeds, args.disable_sensor)
            print(
                json.dumps(
                    {
                        "policy": reference,
                        "disabled_sensors": sorted(set(args.disable_sensor)),
                        "episodes": episodes,
                    },
                    indent=2,
                )
            )
            return 0
        layout = args.layout or "Hazard detour"
        live = LivePreview(args.seeds[0]) if args.live_preview else None
        env = live.env if live else NavigationEnv(layout, args.seeds[0], floor=layouts[layout])
        env.sensors.difference_update(args.disable_sensor)
        policy = make_policy(factory) if factory else None
    except (OSError, TypeError, ValueError) as exc:
        status.failed(str(exc))
        parser.error(str(exc))

    hub = FrameHub()
    lock = Lock()
    stop = Event()
    episode = 0
    sensor_overrides = dict.fromkeys(args.disable_sensor, False)

    def publish(live_frame=None):
        frame = env.frame()
        frame["layouts"] = list(layouts)
        frame["policy"] = reference
        frame["episode"] = episode
        if live_frame is not None:
            frame.update(live_frame)
        hub.publish(frame)

    def on_command(command):
        nonlocal env, episode, policy
        with lock:
            try:
                if live is not None:
                    if command.get("action") != "live_sample":
                        raise ValueError(
                            "Live preview only accepts external pose and audio samples."
                        )
                    now = monotonic()
                    live.update(command.get("pose"), command.get("left"), command.get("right"), now)
                    live_frame = live.snapshot(now)
                    publish(live_frame)
                    return {
                        "ok": True,
                        "live_status": live_frame["live_status"],
                        "observation": live_frame["observation"],
                    }
                match command.get("action"):
                    case "reset":
                        name = command.get("layout", env.layout)
                        seed = command.get("seed", env.seed)
                        if not isinstance(name, str) or name not in layouts:
                            raise ValueError("Choose an available layout.")
                        if type(seed) is not int:
                            raise ValueError("Seed must be an integer.")
                        replacement = NavigationEnv(name, seed, floor=layouts[name])
                        for name, enabled in sensor_overrides.items():
                            if enabled:
                                replacement.sensors.add(name)
                            else:
                                replacement.sensors.discard(name)
                        policy = make_policy(factory) if factory else None
                        env = replacement
                        episode += 1
                    case "sensor":
                        name = command.get("name")
                        enabled = command.get("enabled")
                        if name not in SENSORS or type(enabled) is not bool:
                            raise ValueError("Choose a sensor and set it on or off.")
                        if enabled:
                            env.sensors.add(name)
                        else:
                            env.sensors.discard(name)
                        sensor_overrides[name] = enabled
                    case "step":
                        if not env.success and env.steps < MAX_STEPS:
                            move = command.get("move")
                            if move == "policy":
                                if policy is None:
                                    raise ValueError("Start the demo with a policy factory first.")
                                move = choose_action(policy, env.observe())
                            env.step(move)
                    case _:
                        raise ValueError("Unknown dashboard command.")
            except (TypeError, ValueError) as exc:
                return {"ok": False, "error": str(exc)}
            publish()
            return {"ok": True}

    publish(live.snapshot(monotonic()) if live else None)
    try:
        server = DashboardServer(
            hub, on_command, port=args.http_port, page=dashboard_page()
        ).start()
    except OSError as exc:
        status.failed(f"Could not start the dashboard: {exc}")
        return 5
    try:
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        print(f"Disaster navigation dashboard at {server.url}", flush=True)
        status.ready(server.url)
        if not args.no_open:
            webbrowser.open(server.url)
        while not stop.wait(0.1):
            if live is not None:
                with lock:
                    current = live.snapshot(monotonic())
                    if current["live_status"] != hub.frame["live_status"]:
                        publish(current)
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
