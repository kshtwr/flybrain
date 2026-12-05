"""Load and evaluate local policies against the dashboard's simulation."""

from importlib import import_module

from .sim import ACTIONS, TICK_SECONDS, NavigationEnv

EXAMPLE_POLICY = "disaster_navigation.policy:example_policy"


def load_factory(reference):
    """Resolve an installed Python module and a zero-argument factory."""
    module, separator, name = reference.partition(":")
    if not separator or not module or not name:
        raise ValueError("Policy must use module:factory, for example " + EXAMPLE_POLICY)
    try:
        factory = getattr(import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Could not import policy {reference}: {exc}") from exc
    if not callable(factory):
        raise TypeError(f"Policy factory {reference} must be callable.")
    return factory


def make_policy(factory):
    try:
        policy = factory()
    except Exception as exc:
        raise ValueError(f"Policy factory failed: {exc}") from exc
    if not callable(policy):
        raise TypeError("Policy factory must return a callable that takes one observation.")
    return policy


def choose_action(policy, observation):
    try:
        action = policy(observation)
    except Exception as exc:
        raise ValueError(f"Policy failed: {exc}") from exc
    if not isinstance(action, str) or action not in ACTIONS:
        raise ValueError(f"Invalid policy action {action!r}. Choose from {', '.join(ACTIONS)}.")
    return action


def evaluate(factory, layouts, seeds, disabled):
    """Run identical episodes for each layout/seed and return JSON-ready results."""
    episodes = []
    for name, floor in layouts.items():
        env = NavigationEnv(name, floor=floor)
        env.sensors.difference_update(disabled)
        for seed in seeds:
            policy = make_policy(factory)
            observation = env.reset(seed)
            total_reward = 0.0
            while True:
                action = choose_action(policy, observation)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if terminated or truncated:
                    break
            episodes.append(
                {
                    "layout": name,
                    "seed": seed,
                    "success": terminated,
                    "timed_out": truncated,
                    "steps": env.steps,
                    "seconds": round(env.steps * TICK_SECONDS, 2),
                    "reward": total_reward,
                    **info,
                }
            )
    return episodes


def example_policy():
    """Small reactive example for checking the adapter and the sensor conventions."""

    def decide(observation):
        ranges = observation["ranges"]
        if ranges is not None and ranges[2] < 0.65:
            return "left" if max(ranges[:2]) >= max(ranges[3:]) else "right"
        if observation["hazard_odor"] > 0.35:
            return "reverse"
        difference = observation["right"] - observation["left"]
        if abs(difference) > 0.045:
            return "right" if difference > 0 else "left"
        return "forward"

    return decide
