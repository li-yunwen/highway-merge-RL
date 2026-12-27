"""Direct goal-conditioned control on the two-ramp road."""
from math import radians

import torch
from torch import where

from highway_rl.rl import reward_coef as coef
from highway_rl.simulation.geometry import HALF, LENGTH, OFFSET, WIDTH, boundaries
from highway_rl.simulation.simulator import INITIAL, LIMIT, TensorHighway

from .config import GOAL_RANGE


class GoalMerge(TensorHighway):
    collision_reward = coef.FAILURE_PENALTY

    def __init__(self, n, device="cuda", scenario=None, tasks=None):
        self.tasks = tasks  # Fixed (start y, goal y, goal x) for paired evaluation.
        self.goal_x = torch.zeros(n, device=device, dtype=torch.float64)
        self.goal_y = torch.zeros_like(self.goal_x)
        super().__init__(n, device, scenario=scenario)

    def reset(self, mask):
        super().reset(mask)
        if self.tasks is None:
            start, target, distance = torch.rand(3, self.n, **self.kw)
            y = 3.5 * ((4 * start).floor() - 1)
            gy, gx = 3.5 * (target >= 0.5), GOAL_RANGE[0] + (GOAL_RANGE[1] - GOAL_RANGE[0]) * distance
        else:
            y, gy, gx = self.tasks.T
        self.ego[1].copy_(where(mask, y, self.ego[1]))
        self.old_y.copy_(where(mask, y, self.old_y))
        self.goal_y.copy_(where(mask, gy, self.goal_y))
        self.goal_x.copy_(where(mask, gx, self.goal_x))

        if not self.x.is_cuda or not torch.cuda.is_current_stream_capturing():
            self.resample_overlaps(mask)

    def resample_overlaps(self, mask):
        # At reset, all headings are zero and Ego is at x = 0.
        lanes = mask[:, None, None] & (self.ty == self.ego[1, :, None, None])
        while True:
            overlap = (self.slot < self.count) & (self.x.abs() <= LENGTH)
            lanes = lanes & overlap.any(2, keepdim=True)
            if not lanes.any():
                break
            self._set_queues(lanes, self._draw(INITIAL))

    def observe(self):
        x, y = self.ego[:2]
        own = torch.stack((*self.ego_features(), (self.goal_x - x) / 350, (self.goal_y - y) / 3.5), 1)
        return self.with_traffic(own, both_lanes=True)

    def road_status(self):
        # A vehicle cannot span both outside edges of the 7 m carriageway.
        # Reflect the nearer edge and lane onto the lower entrance geometry.
        x, y, psi, speed, delta = self.ego
        upper = y > 1.75
        local = (x, where(upper, 3.5 - y, y), where(upper, -psi, psi), speed, delta)
        return boundaries(local, self.entry, self.corners)

    def advance(self, a, rate):
        live, hit = self.physics(a, rate)
        off, _ = self.road_status()
        x, y, psi, _, _ = self.ego
        half_span = HALF * psi.sin().abs() + WIDTH * psi.cos().abs()
        inside = (y + OFFSET * psi.sin() - self.goal_y).abs() + half_span <= 1.75
        aligned = inside & (psi.abs() < radians(5))
        crossed = (self.old_x < self.goal_x) & (x >= self.goal_x)
        status = where(crossed, where(aligned, 3, 4), where(self.tick >= LIMIT, 5, 0))
        status = where(hit, 1, where(off, 2, status))
        self.status.copy_(where(live, status, self.status))
        base = -coef.TIME_COST + coef.PROGRESS_WEIGHT * (x - self.old_x) - coef.ACCELERATION_COST * a.square()
        bonus = where(status == 3, coef.SUCCESS_REWARD,
                      where(status == 5, coef.TIMEOUT_PENALTY, where(status != 0, coef.FAILURE_PENALTY, 0.0)))
        bonus = where(status == 1, self.collision_reward, bonus)
        return where(live, base + bonus, 0.)
