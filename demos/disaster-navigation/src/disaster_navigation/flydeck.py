from flybrain_demo_api import DemoSpec

SPEC = DemoSpec(
    id="disaster-navigation",
    title="Disaster navigation",
    summary="Navigate damaged buildings using simulated sight, sound, and smell.",
    module="disaster_navigation.cli",
    supports_mock=True,
    transports=("mock",),
    moves_robot=False,
    guide="README.md",
)
