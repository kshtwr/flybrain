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
