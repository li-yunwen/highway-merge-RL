"""Single-ramp merging with direct control or a cubic path tracker."""

import torch
from torch import where

from highway_rl.baselines import CubicPath, GapTracker, PDTracker
from highway_rl.rl import reward_coef as coef
from highway_rl.simulation.geometry import boundaries
from highway_rl.simulation.simulator import LIMIT, TensorHighway


class Merge(TensorHighway):
    def __init__(self, n, device="cuda", scenario=None, *, dtype=torch.float64):
        route = CubicPath(n, device=device, dtype=dtype)
        self.tracker = PDTracker(route)
        # Keep the original flat tensor names for checkpoint loading and figure replays.
        self.path, self.lane = route.points, route.lane
        self.u, self.curve, self.prev = route.u, route.curve, self.tracker.previous
        super().__init__(n, device, scenario, dtype=dtype)

    def reset(self, mask):
        super().reset(mask)
        self.tracker.reset(mask, self.entry)

    def observe(self):
        own = torch.stack(self.ego_features(), 1)
        return self.with_traffic(own, both_lanes=False)

    def step(self, action, trace=None, acceleration=None):
        """Execute a Slot decision or a Hybrid decision with a supplied acceleration."""
        self.tracker.commit(self.ego, (action != 0) & (self.status == 0))
        if acceleration is None:
            gap = GapTracker(self, action)
            return self.follow(gap.acceleration, trace), gap.shift
        return self.follow(lambda: acceleration, trace), None

    def follow(self, acceleration, trace=None):
        """Advance five 10 Hz ticks under one 2 Hz decision."""
        reward = torch.zeros_like(self.time)
        for _ in range(5):
            a = acceleration()
            rate = self.tracker.steering(self.ego, self.status == 0)
            reward += self.advance(a, rate)
            if trace is not None:
                trace(a, rate)
        return reward

    def road_status(self):
        return boundaries(self.ego, self.entry, self.corners)

    def advance(self, a, rate):
        live, hit = self.physics(a, rate)
        off, merged = self.road_status()
        status = where(hit, 1, where(off, 2, where(merged, 3, where(self.tick >= LIMIT, 5, 0))))
        self.status.copy_(where(live, status, self.status))
        r = -coef.TIME_COST - coef.ACCELERATION_COST * a.square() + coef.PROGRESS_WEIGHT * (self.ego[0] - self.old_x)
        r += where(hit | off, coef.FAILURE_PENALTY,
                   where(merged, coef.SUCCESS_REWARD, where(status == 5, coef.TIMEOUT_PENALTY, 0.0)))
        return where(live, r, 0.0)
