"""Sample training starts independently from the 15 fixed benchmark cases."""

import numpy as np

from highway_rl.drivers.traffic import DriverParameters
from highway_rl.simulation.scenarios import SCENARIOS, Scenario, TrafficCar


def sample_scenario(rng, count=None, road=None):
    road = road or str(rng.choice(["parallel", "ramp"]))
    count = count or int(rng.integers(1, 6))
    x = float(rng.uniform(-80, -40))
    speed = float(rng.uniform(5, 13))

    # In one third of starts, a nearby driver initially matches Ego's speed.
    close = rng.random() < 1 / 3
    offset = rng.uniform(-5, 5) if close else rng.uniform(-25, 25)
    anchor = x + offset
    positions = [anchor]
    add_behind = offset >= 0
    for _ in range(1, count):
        spacing = rng.uniform(12, 45)
        if add_behind:
            positions.insert(0, positions[0] - spacing)
        else:
            positions.append(positions[-1] + spacing)
        add_behind = not add_behind

    cars = []
    for position in positions:
        if close and position == anchor:
            initial = rng.uniform(max(5, speed - 0.5), min(13, speed + 0.5))
        else:
            initial = rng.uniform(5, 13)
        preference = rng.uniform(-6, 6)
        params = DriverParameters(desired_speed=rng.uniform(6, 14), time_headway=rng.uniform(0.7, 2),
                                  yielding=max(0, preference), go_first=max(0, -preference))
        cars.append(TrafficCar(position, initial, params))
    return Scenario("diverse", "sample", "diverse", "", x, speed, tuple(cars), road)


def unseen_scenario(rng):
    """Preserve the original benchmark draw order independently of training."""
    road = str(rng.choice(["parallel", "ramp"]))
    x = float(rng.uniform(-80, -40))
    speed = float(rng.uniform(6, 11))
    offset = rng.uniform(-15, 15)
    count = int(rng.integers(1, 3))
    spacing = rng.uniform(22, 42)
    speeds = rng.uniform(6, 11, count)
    cars = []
    for i in range(count):
        desired = rng.choice([6., 12.])
        headway = rng.choice([0.75, 1.75])
        preference = rng.uniform(-4, 4)
        params = DriverParameters(desired_speed=desired, time_headway=headway,
                                  yielding=max(0, preference), go_first=max(0, -preference))
        dx = offset if i == 0 else offset - spacing if offset >= 0 else offset + spacing
        cars.append(TrafficCar(x + dx, float(speeds[i]), params))
    return Scenario("unseen", "sample", "unseen", "", x, speed, tuple(cars), road)


def test_cases():
    rng = np.random.default_rng(42000)
    for i in range(30):
        yield "unseen", str(i), unseen_scenario(rng)
    for case in SCENARIOS:
        yield "fixed", case.identifier, case


def validation_cases():
    rng = np.random.default_rng(31000)
    return [sample_scenario(rng, count, road)
            for road in ("parallel", "ramp") for count in range(1, 6) for _ in range(6)]
