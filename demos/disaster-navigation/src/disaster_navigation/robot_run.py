"""Physical rescue runner using the workspace's Bittle transport and camera reader."""

import signal
import webbrowser
from math import degrees, radians
from threading import Event, Lock
from time import monotonic

from fly_pursuit.camera import ModuleReader
from flybrain_demo_api import status
from flybrain_demo_api.web import DashboardServer, FrameHub
from flybrain_edge.bittle import Bittle, open_transport
from flybrain_edge.bittle.protocol import LineSplitter

from .board import BoardPolicy
from .live import STALE_SECONDS
from .mission import RescueMission, run_motion
from .policy import load_factory


def run_robot(args, page):
    bot = Bittle(open_transport(port=args.port, ble=args.ble), yaw_sign=args.yaw_sign)
    board = BoardPolicy(bot) if not args.policy else None
    factory = (lambda: board) if board is not None else load_factory(args.policy)
    mission = RescueMission(factory, stride_m=args.stride_m, clearance_m=args.clearance_m)
    reader = ModuleReader(fov_deg=args.camera_fov)
    if not args.external_camera:
        bot.add_rx_listener(reader.feed)
    voice = Event()
    if args.help_token:
        splitter = LineSplitter()

        def voice_line(chunk, _now):
            if any(line.strip() == args.help_token for line in splitter.feed(chunk)):
                voice.set()

        bot.add_rx_listener(voice_line)

    lock = Lock()
    stop = Event()
    hub = FrameHub()
    moving = False
    reset_board = False
    last_camera = -1.0
    imu_sample = None

    def publish():
        hub.publish(mission.frame(monotonic()))

    def command(payload):
        nonlocal reset_board
        with lock:
            try:
                match payload.get("action"):
                    case "target_detection":
                        if not args.external_camera:
                            raise ValueError(
                                "Enable external camera input to send detections here."
                            )
                        if "bearing_deg" not in payload:
                            raise ValueError(
                                "Send a body-relative bearing or null for a missing target."
                            )
                        mission.camera(payload["bearing_deg"], monotonic())
                    case "help":
                        mission.trigger()
                    case "halt":
                        mission.halt("Stopped. Reset at the start mark.")
                    case "reset_mission":
                        if moving or mission.state in ("running", "acquiring"):
                            raise ValueError(
                                "Stop the mission and wait for the robot to settle first."
                            )
                        mission.reset()
                        reset_board = board is not None
                        voice.clear()
                        if board:
                            board.help_requested.clear()
                    case _:
                        raise ValueError("Unknown rescue command.")
            except (TypeError, ValueError) as exc:
                return {"ok": False, "error": str(exc)}
            publish()
            return {"ok": True}

    def refresh(now):
        nonlocal last_camera, imu_sample
        line = reader.last
        if not args.external_camera and line is not None and line.t > last_camera:
            mission.camera(None if line.bearing is None else -degrees(line.bearing), line.t)
            last_camera = line.t
        imu_sample = bot.latest_sample
        if imu_sample is not None and now - imu_sample.t < STALE_SECONDS:
            mission.update_heading(imu_sample.yaw_deg)
            return True
        return False

    def during_motion():
        if stop.wait(0.025):
            return None
        with lock:
            now = monotonic()
            if not refresh(now) or not mission.camera_fresh(now) or mission.state != "running":
                return None
            return mission.pose[2]

    server = None
    try:

        def request_stop(*_):
            stop.set()

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        status.state("connecting", "Connecting to Bittle.")
        bot.connect()
        if board or not args.external_camera:
            # Passive P sends detections. XPB would make its separate head controller move.
            bot.send(b"XP~", echo="X", timeout=1.2)
        if board:
            board.reset()
        if not bot.skill("up", timeout=2.0):
            raise RuntimeError("Bittle did not acknowledge stand.")
        bot.set_joint(0, 0)
        bot.poll_imu(rate_hz=10)
        publish()
        server = DashboardServer(
            hub, command, port=args.http_port, page=page, local_commands=True
        ).start()
        print(f"Camera rescue dashboard at {server.url}", flush=True)
        status.ready(server.url)
        if not args.no_open:
            webbrowser.open(server.url)

        while not stop.wait(0.1):
            # The main loop is the only owner of motor commands and board policy requests.
            with lock:
                now = monotonic()
                if reset_board:
                    board.reset()
                    reset_board = False
                fresh = refresh(now)
                if voice.is_set() or (board is not None and board.help_requested.is_set()):
                    voice.clear()
                    if board:
                        board.help_requested.clear()
                    if mission.state == "armed":
                        mission.trigger()
                if mission.state == "acquiring" and fresh:
                    mission.acquire(now)
                if mission.state != "running":
                    publish()
                    continue
                if not fresh:
                    mission.halt("IMU feed stale. Reset at the start mark.")
                    publish()
                    continue
                action = mission.decide(now)
                heading = mission.pose[2]
                if action in ("left", "right"):
                    mission.desired_heading += radians(15 if action == "right" else -15)
                turn_heading = mission.desired_heading
                moving = action != "wait"
                publish()
            if not moving:
                continue
            try:
                run_motion(
                    bot,
                    action,
                    heading,
                    walk_seconds=args.walk_seconds,
                    sample=during_motion,
                    turn_heading=turn_heading,
                )
            except RuntimeError as exc:
                with lock:
                    mission.halt(f"{exc} Reset at the start mark.")
                    moving = False
                    publish()
                # An unacknowledged stop warrants immediate connection cleanup.
                if "acknowledge stop" in str(exc):
                    raise
            else:
                with lock:
                    if mission.state == "running" and action in ("forward", "reverse"):
                        mission.translated(action, heading)
                    moving = False
                    publish()
        return 0
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        status.failed(str(exc))
        print(f"Camera rescue: {exc}", flush=True)
        return 4
    finally:
        if bot.connected and (board or not args.external_camera):
            try:
                bot.stop_poll_imu()
                bot.rest()
                bot.send(b"Xp~", echo="X", timeout=0.5, quiet=True)
            except (OSError, RuntimeError):
                pass  # close retries rest and releases the link
        bot.close()
        if server:
            server.stop()
