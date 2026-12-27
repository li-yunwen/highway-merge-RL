"""Normalized features from the local observation and the two lane centerlines."""

from math import cos, sin, tan

import numpy as np

from highway_rl.rl.actions import IncrementalTracker
from highway_rl.simulation.observation import Observation

# Ego and road, then the closest car ahead and behind in each lane.
FEATURES = 8 + 4 * 8


def features(seen: Observation, tracker: IncrementalTracker, slot_ids=None) -> np.ndarray:
    s = seen.vehicle.state
    source_y = tracker.source.coords[0][1]
    target_y = tracker.target.coords[0][1]
    remaining = tracker.source.coords[-1][0] - s.x
    values = np.zeros(FEATURES, dtype=np.float32)
    values[:8] = (s.vx / 15, s.psi, s.delta, (s.y - source_y) / 3.5,
                  (target_y - s.y) / 3.5, min(remaining / 100, 1), tracker.offset / (source_y - target_y),
                  max(0, tracker.opening_x - s.x) / 20)
    geometry = seen.vehicle.geometry
    lateral = s.vx * tan(s.delta) * geometry.lr / geometry.wheelbase
    own_vx = s.vx * cos(s.psi) - lateral * sin(s.psi)
    own_vy = s.vx * sin(s.psi) + lateral * cos(s.psi)
    slots = values[8:].reshape(4, 8)
    for other in seen.neighbors:
        x, y = other.position
        dx = (x - s.x) / seen.radius
        lane = int(abs(y - target_y) < abs(y - source_y))
        index = 2 * lane + int(dx < 0)
        slot = slots[index]
        if not slot[0] or abs(dx) < abs(slot[1]):
            if slot_ids is not None:
                slot_ids[index] = other.identifier
            vx, vy = other.velocity
            slot[:] = (1, dx, (y - s.y) / 3.5, (vx - own_vx) / 10,
                       (vy - own_vy) / 10, other.heading - s.psi,
                       other.length / 5, other.width / 2)
    return values
