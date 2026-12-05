"""How cave-rescue appears in Flydeck: a card, a settings form, and how to start it."""

from flybrain_demo_api import DemoSpec, Option

from .brain import BRAINS

SPEC = DemoSpec(
    id="cave-rescue",
    title="Cave rescue",
    summary="The fly's pursuit circuit steers the robot toward a person waving for help.",
    module="cave_rescue.cli",
    needs=(
        "Bittle X (Bluetooth or USB)",
        "XIAO ESP32-S3 Sense camera on the dog's head, USB cable to the laptop (cave_cam)",
        "light: the camera cannot see waving in the dark",
    ),
    moves_robot=True,
    supports_mock=True,
    options=(
        Option(
            "brain",
            "choice",
            "connectome",
            choices=BRAINS,
            label="Brain",
            help="connectome: the fly's pursuit circuit; the others are its variants and three "
            "brains with no neurons",
        ),
        Option(
            "senses",
            "choice",
            "full",
            choices=(
                "full",
                "full-no-hazard",
                "vision",
                "hearing",
                "thermal",
                "smell",
                "vision+hearing",
                "hearing+smell",
            ),
            label="Senses",
            help="which senses the brain uses in the simulated cave: smell = the person's "
            "scent, hazard = gas (the robot itself has only vision)",
            mock_only=True,
        ),
        Option(
            "scene",
            "choice",
            "hidden",
            choices=("hidden", "open"),
            label="Person",
            help="hidden behind two boulders, or in open view",
            mock_only=True,
        ),
        Option(
            "gas",
            "choice",
            "on",
            choices=("on", "off"),
            label="Gas leak",
            help="a gas leak near the route; the dose breathed counts even without hazard smell",
            mock_only=True,
        ),
        Option("seed", "int", 0, minimum=0, maximum=999, label="First cave", mock_only=True),
        Option(
            "rotate",
            "choice",
            "0",
            choices=("0", "90", "180", "270"),
            label="Camera image turned by",
            help="degrees clockwise to make the camera image upright",
        ),
        Option(
            "camera_port",
            "str",
            "",
            label="Camera port",
            help="the camera's /dev/cu.usbmodem... port; empty: found by itself",
        ),
    ),
    guide="README.md",
    http_port=8771,
)
