import pytest
from disaster_navigation.live import LivePreview
from disaster_navigation.sim import FINAL_COURSE, NavigationEnv


def test_live_readings_match_sim_rays_and_preserve_measured_audio():
    preview = LivePreview()
    assert preview.snapshot(1)["live_status"] == "waiting"
    preview.update([2.5, 3.5, 0], 0.2, 0.7, 1)
    state = preview.snapshot(1.1)
    simulated = NavigationEnv(FINAL_COURSE).observe()
    assert state["live_status"] == "ready"
    assert state["observation"] == {
        **simulated,
        "left": 0.2,
        "right": 0.7,
    }
    assert simulated["odor"] == simulated["hazard_odor"] == 0
    preview.update([7.5, 3.5, 0], 0.2, 0.7, 1.2)
    assert preview.snapshot(1.2)["observation"]["ranges"][2] == 0.5
    preview.update([8.5, 3.5, 0], 0.2, 0.7, 1.3)
    assert preview.snapshot(1.3)["live_status"] == "wall_overlap"
    assert preview.snapshot(1.3)["observation"] is None
    assert preview.snapshot(1.9)["live_status"] == "stale"
    assert preview.snapshot(1.9)["observation"] is None


def test_invalid_sample_does_not_refresh_the_feed():
    preview = LivePreview()
    preview.update([2.5, 3.5, 0], 0, 0, 1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        preview.update([3.5, 3.5, 0], float("nan"), 0, 1.4)
    assert preview.snapshot(1.4)["pose"] == (2.5, 3.5, 0)
    assert preview.snapshot(1.5)["live_status"] == "stale"


def test_final_course_wall_blocks_direct_path_but_allows_detour():
    env = NavigationEnv(FINAL_COURSE)
    for _ in range(40):
        env.step("forward")
    assert env.collisions > 0 and not env.success
    env.reset()
    route = [
        ("right", 6),
        ("forward", 23),
        ("left", 6),
        ("forward", 78),
        ("left", 6),
        ("forward", 23),
    ]
    for action, count in route:
        for _ in range(count):
            env.step(action)
            if env.success:
                assert env.collisions == 0
                return
    pytest.fail("The detour did not reach the speaker")
