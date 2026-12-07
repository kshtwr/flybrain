import pytest
from disaster_navigation.sim import FLOORS, MAX_STEPS, NavigationEnv


@pytest.mark.parametrize("layout", FLOORS)
def test_seed_replays_reachable_course(layout):
    env = NavigationEnv(layout, 8)
    original = env.frame()
    for seed in range(25):
        env.reset(seed)
        assert env.start in env.odor_distances
    env.reset(8)
    assert env.frame() == original


def test_odor_reaches_around_wall_and_observations_are_local():
    env = NavigationEnv(floor=("#####", "#S#T#", "#...#", "#####"))
    observation = env.observe()
    assert observation.keys() == {"ranges", "left", "right", "odor", "hazard_odor"}
    assert env.odor_distances[env.start] == 4
    assert 0 < observation["odor"] < 1
    env.sensors.clear()
    assert env.observe() == {"ranges": None, "left": 0, "right": 0, "odor": 0, "hazard_odor": 0}


def test_hazard_detour_reduces_exposure_and_improves_reward():
    def drive(env, route):
        total_reward = 0
        for action, repeats in route:
            for _ in range(repeats):
                _, reward, done, _, _ = env.step(action)
                total_reward += reward
                if done:
                    return total_reward
        pytest.fail("Course was not completed")

    direct = NavigationEnv("Hazard detour")
    direct_reward = drive(direct, [("forward", 110)])
    detour = NavigationEnv("Hazard detour")
    detour_reward = drive(
        detour,
        [
            ("right", 6),
            ("forward", 34),
            ("left", 6),
            ("forward", 106),
            ("left", 6),
            ("forward", 34),
        ],
    )
    assert direct.collisions == detour.collisions == 0
    assert direct.steps < detour.steps
    assert direct.exposure > detour.exposure == 0
    assert detour_reward > direct_reward


def test_hazard_sensor_can_be_disabled_without_removing_exposure():
    env = NavigationEnv(floor=("#####", "#SHT#", "#####"))
    assert env.observe()["hazard_odor"] > 0
    env.sensors.discard("hazard_smell")
    observation, reward, _, _, info = env.step("wait")
    assert observation["hazard_odor"] == 0 < observation["odor"]
    assert info["hazard_exposure"] > 0
    assert reward < -0.01
    env.reset()
    assert env.exposure == 0


def test_collision_reward_and_success():
    env = NavigationEnv(floor=("#####", "#S.T#", "#####"))
    for _ in range(5):
        env.step("reverse")
    assert env.collisions > 0
    for _ in range(20):
        _, reward, terminated, truncated, _ = env.step("forward")
        if terminated:
            break
    assert terminated and not truncated and reward > 0
    with pytest.raises(ValueError, match="Reset"):
        env.step("wait")


def test_wait_times_out_and_beacon_pulses():
    env = NavigationEnv(floor=("#####", "#S.T#", "#####"))
    assert env.observe()["left"] > 0
    for _ in range(4):
        observation, *_ = env.step("wait")
    assert observation["left"] == observation["right"] == 0
    for _ in range(MAX_STEPS - 4):
        _, _, terminated, truncated, _ = env.step("wait")
    assert truncated and not terminated
