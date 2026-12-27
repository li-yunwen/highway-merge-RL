"""Longitudinal control for the four Slot actions."""

import torch

from highway_rl.simulation.geometry import FRONT, HALF, REAR
from highway_rl.simulation.vehicle import ACC_LIMITS


class GapTracker:
    """Choose gap boundaries once per decision and track those vehicles for five ticks."""

    def __init__(self, env, action):
        self.env = env
        dx, _, seen = (a[:, 0] for a in env.traffic())
        # Vehicles are ordered by decreasing x. A missing boundary is unconstrained.
        slots = env.slot
        front = torch.where(seen & (dx >= 0), slots, -1).amax(1)
        rear = torch.where(seen & (dx < 0), slots, slots.numel()).amin(1)
        ahead = (action == 3) & (front >= 0)
        behind = (action == 2) & (rear < slots.numel())
        self.shift = ahead.long() - behind.long()
        ids = torch.stack(
            (torch.where(ahead, front, rear + behind.long()),
             torch.where(behind, rear, front - ahead.long())), 1
        )
        self.indices = ids.clamp(0, slots.numel() - 1)
        self.valid = (ids == self.indices) & seen.gather(1, self.indices)

    def acceleration(self):
        env = self.env
        dx, speed, seen = (a[:, 0].gather(1, self.indices) for a in env.traffic())
        v = env.ego[3]
        space = HALF + 2 + 0.5 * v
        cmd = 0.3 * dx + 0.8 * (speed - v[:, None])
        rear, front = (seen & self.valid).T
        lo = torch.where(rear, cmd[:, 0] + 0.3 * (space - REAR), -torch.inf)
        hi = torch.where(front, cmd[:, 1] - 0.3 * (FRONT + space), torch.inf)
        cruise = (0.8 * (10 - v)).clamp(min=lo, max=hi)
        return torch.where(lo > hi, (lo + hi) / 2, cruise).clamp(*ACC_LIMITS)
