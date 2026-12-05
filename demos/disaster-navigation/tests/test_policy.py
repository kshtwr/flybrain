import pytest
from disaster_navigation.policy import choose_action, evaluate


def test_evaluator_passes_local_observations_and_restarts_policy_each_episode():
    episodes_started = []

    def factory():
        observations = []
        episodes_started.append(observations)

        def act(observation):
            assert set(observation) == {"ranges", "left", "right", "odor", "hazard_odor"}
            assert observation["ranges"] is None
            observations.append(observation)
            return "forward"

        return act

    layouts = {"Corridor": ("#####", "#S.T#", "#####")}
    results = evaluate(factory, layouts, seeds=[2, 2], disabled=["sight"])
    assert len(episodes_started) == 2
    assert episodes_started[0] == episodes_started[1]
    assert results[0] == results[1]
    assert results[0]["success"] and results[0]["collisions"] == 0


def test_invalid_action_gets_a_clear_error():
    with pytest.raises(ValueError, match="Invalid policy action 'jump'"):
        choose_action(lambda observation: "jump", {})
