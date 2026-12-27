"""Sample or fix the traffic density for each episode."""

import torch

from .config import SPARSE_FACTOR, TRAFFIC
from .environment import GoalMerge


class DensityGoal(GoalMerge):
    def __init__(self, n, device="cuda", scenario=None, tasks=None, density=None):
        self.fixed_density = density
        self.density = torch.zeros(n, dtype=torch.long, device=device)
        super().__init__(n, device, scenario, tasks)

    def reset(self, mask):
        if self.fixed_density is None:
            level = torch.randint(len(TRAFFIC), (self.n,), device=self.density.device)
            self.density.copy_(torch.where(mask, level, self.density))
        else:
            self.density.fill_(self.fixed_density)
        super().reset(mask)

    def _draw(self, size):
        # Includes main-lane overlap retries and new arrivals.
        gap, *other = super()._draw(size)
        factor = torch.where(self.density == 1, SPARSE_FACTOR, 1)
        return (gap * factor[:, None, None], *other)

    def _set_queues(self, mask, draws):
        super()._set_queues(mask, draws)
        self.count.masked_fill_((self.density == 0)[:, None, None], 0)
