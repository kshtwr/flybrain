from flybrain_demo_api import DemoSpec, Option

SPEC = DemoSpec(
    id="disaster-navigation",
    title="Disaster navigation",
    summary="Navigate damaged buildings using simulated sight, sound, and smell.",
    module="disaster_navigation.cli",
    supports_mock=True,
    transports=("mock",),
    moves_robot=False,
    options=(
        Option(
            "live_preview",
            "bool",
            False,
            label="Live demo preview",
            help="Show external pose and audio on the Final demo course. Leave policy blank.",
        ),
        Option(
            "policy",
            "str",
            "",
            label="Policy factory",
            help="Optional Python module:factory. Leave blank for manual driving.",
        ),
    ),
    guide="README.md",
)

ROBOT_SPEC = DemoSpec(
    id="camera-rescue",
    title="Camera rescue (robot)",
    summary="Follow a camera target around a virtual wall using fixed-start tracking.",
    module="disaster_navigation.cli",
    transports=("ble", "usb"),
    supports_mock=False,
    moves_robot=True,
    needs=("Bittle X with AI Vision and Fly Pursuit firmware",),
    options=(
        Option("stride_m", "float", 0.0, label="Measured stride (m)", minimum=0, maximum=0.2),
        Option("clearance_m", "float", 0.0, label="Clearance radius (m)", minimum=0, maximum=0.5),
        Option(
            "walk_seconds", "float", 0.0, label="Walk command duration (s)", minimum=0, maximum=0.5
        ),
        Option(
            "camera_fov", "float", 60.0, label="Camera field of view (°)", minimum=1, maximum=179
        ),
        Option("yaw_sign", "choice", "-1", choices=("-1", "1"), label="Firmware yaw sign"),
        Option("help_token", "str", "", label="Voice Help serial token"),
        Option(
            "external_camera", "bool", False, label="Receive camera detections from local bridge"
        ),
        Option(
            "policy",
            "str",
            "",
            label="Laptop policy (optional)",
            help="Leave blank for onboard Fly Pursuit.",
        ),
    ),
    guide="README.md",
)
