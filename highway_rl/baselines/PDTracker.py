"""Shared lateral control for Rule, Slot and Hybrid merging."""

import torch

from highway_rl.simulation.vehicle import AXLE_DISTANCE, MAX_STEERING_RATE

from .CubicPath import CubicPath


class PDTracker:
    """Track a cubic path at 10 Hz with independent heading history per vehicle."""

    def __init__(self, path: CubicPath):
        self.path = path
        self.previous = torch.full_like(path.points[:, 0, 0], float("nan"))

    def reset(self, mask, entry):
        self.path.reset(mask, entry)
        self.previous.masked_fill_(mask, float("nan"))

    def commit(self, ego, requested, *, rule=False):
        changed = self.path.commit(ego, requested, rule=rule)
        self.previous.masked_fill_(changed, float("nan"))

    def steering(self, state, live):
        """Project the rear axle onto the polyline and aim 8 m ahead."""
        x, y, psi, _, delta = state
        px, py = self.path.points.unbind(1)
        dx, dy = px.diff(), py.diff()
        rx = (x - AXLE_DISTANCE * psi.cos())[:, None]
        ry = (y - AXLE_DISTANCE * psi.sin())[:, None]
        norm = (dx.square() + dy.square()).clamp_min(1e-24)
        u = (((rx - px[:, :-1]) * dx + (ry - py[:, :-1]) * dy) / norm).clamp(0, 1)
        dist = (px[:, :-1] + dx * u - rx).square() + (py[:, :-1] + dy * u - ry).square()
        i = dist.argmin(1, keepdim=True)
        length = norm.sqrt()
        ends = length.cumsum(1)
        target = (ends - length * (1 - u)).gather(1, i) + 8
        j = (ends < target).sum(1, keepdim=True).clamp_max(dx.shape[1] - 1)
        frac = (1 + (target - ends.gather(1, j)) / length.gather(1, j)).clamp(0, 1)
        tx = px.gather(1, j) + frac * dx.gather(1, j)
        ty = py.gather(1, j) + frac * dy.gather(1, j)
        err = torch.atan2(ty - ry, tx - rx).flatten() - psi
        err = torch.atan2(err.sin(), err.cos())
        # Suppress the derivative term on the first tick of each new path.
        de = torch.where(self.previous.isnan(), 0.0, err - self.previous)
        self.previous.copy_(torch.where(live, err, self.previous))
        return (4 * (0.8 * err + 1.5 * de - delta)).clamp(-MAX_STEERING_RATE, MAX_STEERING_RATE)
