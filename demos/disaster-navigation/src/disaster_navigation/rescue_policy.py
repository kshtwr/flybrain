"""Connectome and proportional reference policies for the fixed rescue course."""

from math import radians

from flybrain_models.pursuit import ProportionalSteer, PursuitCircuit


def _controller(brain):
    phase = "seek"
    remaining = 0
    previous_odor = -1.0
    lost_turn = 0

    def act(observation):
        nonlocal phase, remaining, previous_odor, lost_turn
        bearing = observation["target_bearing_deg"]
        ranges = observation["ranges"]
        odor = observation["odor"]
        turn = brain.step(None if bearing is None else -radians(bearing), 0.1).turn
        falling = previous_odor >= 0 and odor + 0.02 < previous_odor
        previous_odor = odor
        if phase == "seek" and ranges[2] < 1.3:
            phase, remaining = "turn_right", 6
        if phase == "turn_right":
            remaining -= 1
            if remaining == 0:
                phase = "along_wall"
            return "right"
        if phase == "along_wall":
            if ranges[0] < 2.0:
                return "forward"
            phase, remaining = "clear_corner", 6
        if phase == "clear_corner":
            remaining -= 1
            if remaining == 0:
                phase, remaining = "turn_left", 6
            return "forward"
        if phase == "turn_left":
            remaining -= 1
            if remaining == 0:
                phase = "cross"
            return "left"
        if phase == "cross":
            if ranges[0] < 2.0:
                return "forward"
            phase, remaining = "cross_clear", 6
        if phase == "cross_clear":
            remaining -= 1
            if remaining == 0:
                phase = "reacquire"
            return "forward"
        if phase == "reacquire":
            if bearing is None:
                return "left"
            phase = "seek"
        if bearing is not None:
            lost_turn = 0
            if abs(bearing) <= 12:
                return "forward"
            if abs(turn) > 0.03:
                return "left" if turn > 0 else "right"
            return "wait"
        if falling:
            lost_turn = 3
        if lost_turn:
            lost_turn -= 1
            return "right"
        return "forward"

    return act


def connectome():
    return _controller(PursuitCircuit.from_pack())


def proportional():
    return _controller(ProportionalSteer())
