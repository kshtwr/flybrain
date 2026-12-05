"""Serve the simulator through the Flydeck dashboard protocol."""

import argparse
import signal
import webbrowser
from importlib.resources import files
from pathlib import Path
from threading import Event, Lock

from flybrain_demo_api import status
from flybrain_demo_api.web import DashboardServer, FrameHub

from .sim import FLOORS, MAX_STEPS, SENSORS, NavigationEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="run the simulator")
    parser.add_argument("--http-port", type=int, default=0)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--floor", type=Path, help="load a custom text occupancy grid")
    args = parser.parse_args()
    layouts = dict(FLOORS)
    try:
        if args.floor:
            layouts["Imported floor"] = args.floor.read_text(encoding="utf-8").splitlines()
        env = NavigationEnv(floor=layouts["Clinic"])
        for name, floor in layouts.items():
            NavigationEnv(name, floor=floor)
    except (OSError, ValueError) as exc:
        status.failed(str(exc))
        parser.error(str(exc))

    hub = FrameHub()
    lock = Lock()
    stop = Event()

    def publish():
        frame = env.frame()
        frame["layouts"] = list(layouts)
        hub.publish(frame)

    def on_command(command):
        nonlocal env
        with lock:
            try:
                match command.get("action"):
                    case "reset":
                        name = command.get("layout", env.layout)
                        seed = command.get("seed", env.seed)
                        if not isinstance(name, str) or name not in layouts:
                            raise ValueError("Choose an available layout.")
                        if type(seed) is not int:
                            raise ValueError("Seed must be an integer.")
                        replacement = NavigationEnv(name, seed, floor=layouts[name])
                        replacement.sensors = env.sensors.copy()
                        env = replacement
                    case "sensor":
                        name = command.get("name")
                        enabled = command.get("enabled")
                        if name not in SENSORS or type(enabled) is not bool:
                            raise ValueError("Choose a sensor and set it on or off.")
                        if enabled:
                            env.sensors.add(name)
                        else:
                            env.sensors.discard(name)
                    case "step":
                        if not env.success and env.steps < MAX_STEPS:
                            env.step(command.get("move"))
                    case _:
                        raise ValueError("Unknown dashboard command.")
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            publish()
            return {"ok": True}

    publish()
    page = files(__package__).joinpath("static", "index.html").read_bytes()
    try:
        server = DashboardServer(hub, on_command, port=args.http_port, page=page).start()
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
            pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
