"""cave-rescue: a Bittle searches a cave for a person; the fly's pursuit circuit steers it.

    uv run cave-rescue --mock --open                   # the simulated cave, live map
    uv run cave-rescue --mock --benchmark 100          # which senses and which brains work
    uv run cave-rescue --mock --senses hearing+smell   # no eyes: ears and two antennae
    uv run cave-rescue --mock --trace 3                # one cave, step by step, in the terminal
    uv run cave-rescue --watch --open                  # the ESP32 camera only: does it see waving?
    uv run flybrain-bittle ble-run -- uv run cave-rescue --ble BittleC0_SSP --i-have-space --open

Ten times a second: perception turns sensor data into cues (a person waving, calling for help,
a warm body, their scent, gas, a blast, an obstacle) -> the brain fuses them into one bearing and decides
(approach, back away from a blast, clear an obstacle, or search) -> the fly's pursuit circuit
turns the bearing into a turn rate -> the turn and speed pick one of the robot's gaits.

On the real robot the only sense is the XIAO ESP32-S3 Sense camera (waving and light); the
simulator has all of them. Without --i-have-space a real robot stands and only shows what it
would do.
"""

from __future__ import annotations

import argparse
import base64
import math
import signal
import sys
import threading
import time
import webbrowser
from importlib import resources

from flybrain_demo_api import status
from flybrain_demo_api.web import DashboardServer, FrameHub

from .brain import BRAINS, DT, Brain, Senses
from .gaits import Legs, LookAndTurn, choose_gait, heading_step
from .perception import WaveDetector, light_level

NAME = "cave-rescue"
FOUND_PAUSE_S = 3.0  # simulator: show the rescue this long, then the next cave


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=NAME, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    link = p.add_mutually_exclusive_group()  # the Flydeck contract: --mock, --port, --ble
    link.add_argument("--mock", action="store_true", help="the simulated cave (no hardware)")
    link.add_argument("--port", metavar="PATH", help="the robot's USB serial port")
    link.add_argument(
        "--ble",
        nargs="?",
        const="",
        default=None,
        metavar="NAME",
        help="the robot over Bluetooth; optional name, e.g. BittleC0_SSP",
    )
    link.add_argument("--watch", action="store_true", help="the camera only, no robot")
    p.add_argument("--http-port", type=int, default=8771, help="dashboard port (0 = any)")
    p.add_argument("--open", action="store_true", help="open the dashboard in a browser")
    p.add_argument("--no-open", action="store_true", help="never open a browser")
    p.add_argument("--i-have-space", action="store_true", help="let the real robot walk")
    p.add_argument("--duration", type=float, default=0, help="stop after S seconds (0: never)")
    p.add_argument("--brain", choices=BRAINS, default="connectome", help="what steers")
    p.add_argument(
        "--senses",
        choices=list(Brain.MODES),
        default=None,
        help="which cues the brain uses (default: full in the simulator, vision on the robot)",
    )

    sim = p.add_argument_group("simulator")
    sim.add_argument("--seed", type=int, default=0, help="which cave")
    sim.add_argument(
        "--scene",
        choices=["hidden", "open"],
        default="hidden",
        help="hidden: the person is behind two boulders; open: the boulders are to the side",
    )
    sim.add_argument(
        "--gas",
        choices=["on", "off"],
        default="on",
        help="a gas leak near the route (smelled by the hazard sense; the dose counts anyway)",
    )
    sim.add_argument("--benchmark", type=int, metavar="N", default=0, help="N caves per row")
    sim.add_argument("--trace", type=int, metavar="SEED", default=None, help="print one cave")

    cam = p.add_argument_group("camera (XIAO ESP32-S3 Sense on USB)")
    cam.add_argument(
        "--camera-port",
        default="",
        help="its serial port (default: found by id), or tcp://192.168.4.1:8888 for the XIAO "
        "over WiFi (camera_test firmware; join its network flybrain-cam first)",
    )
    cam.add_argument("--camera-fov", type=float, default=60.0, help="degrees across the image")
    cam.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="turn the image clockwise by this much (how the camera sits on the dog)",
    )
    cam.add_argument(
        "--mirror",
        action="store_true",
        help="flip the picture left-right (a XIAO on one Bittle's head was found mirrored: "
        "a target on the dog's right showed on the picture's left)",
    )
    cam.add_argument("--warmup-s", type=float, default=2.0, help="ignore the first frames")

    obj = p.add_argument_group("seeing the target by name (YOLO-World; see objects.py)")
    obj.add_argument(
        "--target",
        default="",
        help='what the person looks like or holds, e.g. "person" or "yellow flower, flower" '
        "(any name counts). Adds a 'see' cue that works while walking",
    )
    obj.add_argument(
        "--conf",
        type=float,
        default=0.07,
        help="--target: minimum detection score (a sunflower a metre away scored 0.10-0.20)",
    )
    obj.add_argument(
        "--stop-width",
        type=float,
        default=0.6,
        help="--target: found when its box is this wide (share of the picture): stand",
    )

    st = p.add_argument_group("gaits")
    st.add_argument("--spin-turn", type=float, default=60.0, help="deg/s: turn in place above")
    st.add_argument("--curve-turn", type=float, default=25.0, help="deg/s: walk in a curve above")
    st.add_argument("--min-gait-s", type=float, default=1.2, help="let a gait run this long")
    st.add_argument(
        "--memory-straight-deg",
        type=float,
        default=10.0,
        help="steering from memory (target not seen this moment): walk straight when it was "
        "within this many degrees of ahead; never turn on the spot",
    )
    st.add_argument(
        "--turn-sign", type=int, choices=[1, -1], default=1, help="-1 if vtL turns the robot right"
    )
    return p


def fail(code: int, message: str) -> int:
    print(f"{NAME}: {message}", file=sys.stderr)
    status.failed(message)
    return code


def circuit_info(brain: Brain) -> dict:
    out = brain.last_out
    if out is None:
        return {}
    return {
        "turn_deg_s": round(math.degrees(out.turn), 1),
        "dna02": [round(out.dna02_left, 3), round(out.dna02_right, 3)],
        "aotu019": [round(out.aotu019_left, 3), round(out.aotu019_right, 3)],
        "aotu025": [round(out.aotu025_left, 3), round(out.aotu025_right, 3)],
    }


def main(argv: list[str] | None = None, camera=None, bot=None) -> int:
    a = build_parser().parse_args(argv)
    real_robot = a.port is not None or a.ble is not None
    # with a named target the wave detector only adds noise (people moving in the background)
    senses = a.senses or ("full" if a.mock else ("object" if a.target else "vision"))

    if a.benchmark or a.trace is not None:
        if not a.mock:
            return fail(2, "--benchmark and --trace run on the simulator: add --mock")
        from .sim import compare_brains, evaluate, run_cave

        if a.trace is not None:
            print(
                run_cave(
                    a.trace,
                    senses,
                    True,
                    a.brain,
                    trace=True,
                    hidden=a.scene == "hidden",
                    hazard=a.gas == "on",
                )
            )
        else:
            evaluate(a.benchmark, a.brain)
            compare_brains(a.benchmark, senses, hidden=False)
            compare_brains(a.benchmark, senses, hidden=True)
        return 0
    if not a.mock and not ({"wave", "see"} & Brain.MODES[senses]):
        return fail(2, "on the robot the camera is the only sense: use --senses vision")

    # Safety rule 1: the first Ctrl-C / Stop / SIGTERM only asks the loop to finish.
    stop = threading.Event()

    def on_signal(*_):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop.set()

    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGINT, on_signal), signal.signal(signal.SIGTERM, on_signal)

    walking = a.mock or (real_robot and a.i_have_space)
    if real_robot and not a.i_have_space:
        print(f"{NAME}: observe only: add --i-have-space to let the robot walk", flush=True)

    # ---- the camera (not in the simulator: the cave hands the brain its cues directly)
    if camera is None and not a.mock and a.camera_port.startswith("tcp://"):
        from .camera import TcpCamera

        camera = TcpCamera(a.camera_port)  # the XIAO over WiFi
    if camera is None and not a.mock:
        from .camera import XiaoCamera, find_camera_port, usb_ports

        port = a.camera_port or find_camera_port(skip=(a.port,))
        if not port:
            found = ", ".join(usb_ports()) or "none"
            return fail(
                4,
                "ESP32 camera not found: plug its USB cable into the laptop (and flash "
                f"firmware/xiao-esp32s3/cave_cam), or give --camera-port. USB ports now: {found}",
            )
        camera = XiaoCamera(port)

    # ---- the robot
    status.state("connecting")
    if bot is None and not a.watch:
        from flybrain_edge.bittle import Bittle, MockBittle, MockTransport, open_transport

        bot = Bittle(
            MockTransport(MockBittle()) if a.mock else open_transport(port=a.port, ble=a.ble)
        )
    if bot is not None:
        from flybrain_edge.bittle import TransportError
        from flybrain_edge.bittle.robot import BittleError

        print("connecting to the robot ...", flush=True)
        try:
            bot.connect(boot_timeout=0.5 if a.mock else 12.0)
        except (TransportError, BittleError, OSError) as e:
            return fail(4, f"cannot connect to the robot: {e}")

    hub = FrameHub()
    new_cave = threading.Event()

    def on_command(cmd: dict) -> dict:  # dashboard buttons
        if cmd.get("action") == "next_cave" and a.mock:
            new_cave.set()
            return {"ok": True}
        return {"ok": False, "error": "unknown action"}

    page = resources.files("cave_rescue").joinpath("static/index.html").read_bytes()
    try:
        server = DashboardServer(hub, on_command, port=a.http_port, page=page).start()
    except OSError as e:
        if bot is not None:
            bot.close()
        return fail(5, f"dashboard port {a.http_port} unavailable ({e})")
    print(f"{NAME}: dashboard at {server.url}", flush=True)
    if a.open and not a.no_open:
        webbrowser.open(server.url)

    legs = Legs(bot if walking else None, a.min_gait_s, a.turn_sign)
    brain = Brain(senses, tools=a.mock, steer=a.brain)
    wave = WaveDetector(fov_deg=a.camera_fov)
    seer = None
    if a.target and not a.mock:
        from .objects import ObjectSeer

        names = [n.strip() for n in a.target.split(",") if n.strip()]
        print(f"loading YOLO-World for {names} ...", flush=True)
        seer = ObjectSeer(names, a.conf, a.camera_fov, a.rotate, a.mirror)
    seen = None
    # Blind follow: the robot's heading, counted from the gaits it runs (see gaits.heading_step),
    # so when the camera drops out the brain keeps walking to where the target was.
    heading = 0.0
    last_tick = time.monotonic()
    last_width = 0.0  # how wide the target was when last seen (share of the picture)
    last_print = 0.0
    # searching: the wave detector needs the robot to stand still and look for 3 s; the object
    # detector sees while moving, so a short look is enough
    looker = LookAndTurn(look_s=1.0 if a.target else 3.0)
    cave = None
    seed = a.seed
    if a.mock:
        from .sim import Cave

        cave = Cave(seed, hidden=a.scene == "hidden", hazard=a.gas == "on")
    found_at: float | None = None
    rescues = 0
    info = {
        "mode": "simulator" if a.mock else ("camera only" if a.watch else "robot"),
        "link": getattr(getattr(bot, "transport", None), "description", None),
        "robot": getattr(bot, "model", None),
        "brain": a.brain,
        "senses": senses,
        "walking": walking,
    }

    code = 0
    t0 = last = time.monotonic()
    last_frame_t = last_pub_jpeg = 0.0
    try:
        if bot is not None:
            print("standing up ...", flush=True)
            bot.stand()
            bot.set_joint(0, 0)  # head straight: the camera looks where the body points
        if camera is not None:
            try:
                camera.start()
            except OSError as e:
                return (code := fail(4, f"camera port {camera.port}: {e}"))
        status.ready(server.url)
        status.state("running", "searching" if walking else "observing")
        print(f"brain: {a.brain}; senses: {senses}; walking: {walking}", flush=True)
        while not stop.wait(max(0.0, DT - (time.monotonic() - last))):
            now = time.monotonic()
            last = now
            close = False  # robot: the seen target fills the view
            if a.duration and now - t0 > a.duration:
                break
            frame = dict(info, t=round(now - t0, 1), rescues=rescues)

            if cave is not None:  # ---------------------------------------- simulator
                if new_cave.is_set() or (found_at and now - found_at > FOUND_PAUSE_S):
                    new_cave.clear()
                    seed += 1
                    cave = Cave(seed, hidden=a.scene == "hidden", hazard=a.gas == "on")
                    brain = Brain(senses, tools=True, steer=a.brain)
                    found_at = None
                if found_at is None:
                    s = cave.senses()
                    act = brain.decide(s)
                    cave.step(act)
                    gait = choose_gait(act, a.spin_turn, a.curve_turn)
                    if cave.done() or cave.t >= cave.MAXT:
                        if cave.done():
                            rescues += 1
                        found_at, gait = now, "up"
                else:
                    s = Senses(odor=(0.0, 0.0), hazard=(0.0, 0.0))
                    act, gait = {"tool": None, "lamp": False}, "up"
                legs.want(gait, now)
                frame.update(cave=cave.snapshot(), seed=seed, light=s.light, sound=s.sound_level)
                frame["blast"] = s.blast
                frame["ears"] = [round(cave.left, 3), round(cave.right, 3)]
                frame["smell"] = [round(v, 3) for v in s.odor]
                frame["gas"] = [round(v, 3) for v in s.hazard]
                frame["detour_deg"] = round(math.degrees(brain.detour), 1)
                frame["range_cm"] = None if s.range_cm is None else round(s.range_cm)
            else:  # --------------------------------------------------------- camera
                if camera.error:
                    code = fail(1, camera.error)
                    break
                jpeg, t_frame = camera.latest()
                heading += heading_step(legs.current, now - last_tick)
                last_tick = now
                blind = now - t0 >= a.warmup_s and (jpeg is None or now - t_frame > 0.5)
                cues, light, bright = [], "bright", None
                if jpeg is not None and t_frame != last_frame_t and now - t0 >= a.warmup_s:
                    last_frame_t = t_frame
                    from .camera import to_gray

                    try:
                        gray = to_gray(jpeg, a.rotate, a.mirror)
                    except Exception:  # noqa: BLE001 - a torn frame: skip it
                        gray = None
                    shown = jpeg
                    if seer is not None and gray is not None:
                        seen, shown = seer.look(jpeg)  # works while walking, unlike waving
                    if gray is not None:
                        light, bright = light_level(gray)
                        if legs.current != "up":
                            wave.reset()  # walking moves the whole picture: look only when still
                        else:
                            cue = wave.update(gray)
                            cues = [cue] if cue else []
                        if seen is not None:
                            cues.append(seen.cue)
                    if now - last_pub_jpeg > 0.2:  # 5 pictures a second to the dashboard
                        frame["jpeg"] = base64.b64encode(shown).decode("ascii")
                        last_pub_jpeg = now
                if seen is not None and cues:
                    last_width = seen.width
                s = Senses(cues=cues, light=light, blind=blind)
                act = brain.decide(s, heading=heading)
                gait = choose_gait(act, a.spin_turn, a.curve_turn)
                if brain.state == "search":  # stand to look, turn, look again
                    gait = "up" if blind else looker.gait(now, brain.scan_dir)  # no eyes: wait
                else:
                    looker.reset()
                if brain.state == "approach" and not cues:
                    # Steering from memory only (not seeing it now): a turn on the spot runs at
                    # least --min-gait-s at ~45 deg/s and overshoots a 10-20 deg error, then
                    # swings back (seen on the robot). Curve gently, or walk on when near ahead.
                    tb = brain.target_bearing()
                    if tb is not None and abs(math.degrees(tb)) < a.memory_straight_deg:
                        gait = "wkF"
                    elif gait in ("vtL", "vtR"):
                        gait = "wkL" if gait == "vtL" else "wkR"
                close = seen is not None and seen.width >= a.stop_width and bool(cues)
                if blind and last_width >= 0.8 * a.stop_width:
                    close = True  # it was nearly there when the camera dropped: don't walk into it
                frame["blind"] = blind
                if close:  # the target fills the view: found, stand by it
                    gait = "up"
                frame["seen"] = (
                    None
                    if not cues or seen is None
                    else [seen.label, round(seen.score, 2), round(seen.width, 2)]
                )
                legs.want(gait, now)
                if now - last_print >= 1.0:  # one line a second: why it does what it does
                    last_print = now
                    sees = (
                        f"{seen.label} {seen.score:.2f} at {math.degrees(seen.cue.bearing):+.0f} deg"
                        f" width {seen.width:.2f}"
                        if seen is not None and cues
                        else ("BLIND (camera down)" if blind else "nothing")
                    )
                    why = "found (close)" if close else brain.state
                    print(
                        f"{now - t0:6.1f}s  sees: {sees:42s} brain: {why:13s} "
                        f"gait: {gait:4s} running: {legs.current}",
                        flush=True,
                    )
                frame.update(light=light, brightness=None if bright is None else round(bright))
                frame.update(motion=round(wave.motion, 3), frames=camera.frames)
                if camera.frames == 0 and now - t0 > 8:
                    status.state("attention", "no pictures from the camera: check its cable")
                elif light == "dark":
                    status.state("attention", "too dark for the camera: add light")
            frame.update(
                state="found" if (found_at or close) else brain.state,
                gait=gait,
                gait_running=legs.current,
                commands_sent=legs.sent,
                cues=[
                    [c.kind, round(math.degrees(c.bearing), 1), round(c.conf, 2)] for c in s.cues
                ],
                lamp=bool(act.get("lamp")),
                tool=act.get("tool"),
                target_deg=None
                if brain.target_bearing() is None
                else round(math.degrees(brain.target_bearing()), 1),
                circuit=circuit_info(brain),
            )
            if bot is not None:
                frame["low_power"] = bot.low_power
            hub.publish(frame)
    except Exception as e:  # noqa: BLE001 - any error must still rest the robot
        code = fail(1, f"error: {e}")
    finally:
        server.stop()
        if camera is not None:
            camera.stop()
        if bot is not None:
            bot.close()  # always rests the robot
        if previous is not None:
            signal.signal(signal.SIGINT, previous[0])
            signal.signal(signal.SIGTERM, previous[1])
        print(f"{NAME}: done; gait commands sent: {legs.sent}; rescues: {rescues}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
