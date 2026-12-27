"""Seeded NumPy draws of road geometry and traffic for reproducible evaluation."""

from math import ceil

import numpy as np

from . import SLOTS, traffic_distributions as dist

ARRIVALS = 24  # Extra vehicles per lane after the initial queue.


def _vehicle(rng, spacing, horizon):
    """Preserve the original draw order, including conditional braking draws."""
    gap = spacing * dist.GAP_FACTOR.sample(rng)
    speeds = dist.SLOW_SPEED if rng.random() < dist.SLOW_PROBABILITY else dist.REGULAR_SPEED
    desired = speeds.sample(rng)
    speed = desired * dist.INITIAL_SPEED_FACTOR.sample(rng)
    headway = dist.HEADWAY.sample(rng)
    if rng.random() < dist.BRAKE_PROBABILITY:
        delay = rng.uniform(dist.MIN_BRAKE_DELAY, horizon)
        stop = delay + dist.BRAKE_DURATION.sample(rng)
        duration = stop - delay  # Match the recorded start/stop subtraction.
        force = dist.BRAKE_DECELERATION.sample(rng)
    else:
        delay, duration, force = dist.NO_BRAKE_DELAY, 0.0, 0.0
    return gap, desired, speed, headway, delay, duration, force


def road(seed):
    """Return the road configuration and per-lane queue and arrival draws."""
    rng = np.random.default_rng(seed)
    entry = dist.RAMP_LENGTH.sample(rng)
    traffic_x = entry + dist.TRAFFIC_OFFSET.sample(rng)
    speed = dist.EGO_SPEED.sample(rng)
    spacing = dist.BASE_SPACING.sample(rng, size=2)
    traffic_end = traffic_x + dist.TRAFFIC_END_OFFSET
    horizon = dist.brake_horizon(traffic_end, ceil)
    tape = np.zeros((7, 2, SLOTS))
    for lane, stream in enumerate(rng.spawn(2)):
        x = traffic_end + dist.QUEUE_BUFFER
        i = 0
        while x >= dist.INFLOW_X:
            tape[:, lane, i] = _vehicle(stream, spacing[lane], horizon)
            x -= tape[0, lane, i]
            i += 1
        for j in range(i, i + ARRIVALS):
            tape[:, lane, j] = _vehicle(stream, spacing[lane], horizon)
    return [entry, traffic_x, speed, *spacing], tape
