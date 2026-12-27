"""Rule baseline for merging from the entrance into the right lane."""

import numpy as np
import torch

from highway_rl.simulation import ENTRY, LEFT, RIGHT
from highway_rl.simulation.vehicle import ACC_LIMITS


class RuleBasedController:
    """Reconsider the lane and speed at 2 Hz and track the desired speed at 10 Hz."""

    def __init__(self, env):
        self.env = env

    def plan(self):
        """Choose the next speed and initiate a merge when the gap is clear."""
        env = self.env
        dx, speed, seen = env.traffic()
        rows = []
        for side in (dx >= 0, dx < 0):
            dist, i = torch.where(seen & side, dx.abs(), 1e6).min(2, keepdim=True)
            rows.append(torch.cat((dist < 1e6, dx.gather(2, i), speed.gather(2, i)), 2))
        traffic = torch.stack(rows, 2).float().numpy()
        x, y, _, v, _ = env.ego
        ego = torch.stack((v, y, env.lane, env.entry - x), 1).float().numpy()
        lanes, speeds = zip(*(self.decide(*own, cars) for own, cars in zip(ego, traffic)))
        change = (torch.tensor(lanes) != env.lane) & (env.status == 0)
        env.tracker.commit(env.ego, change, rule=True)
        self.desired_speed = torch.tensor(speeds)

    @staticmethod
    def decide(v, y, lane, remaining, traffic):
        """Choose a lane and desired speed using the nearest leader and follower per lane."""
        lane = int(lane)
        speed = 15
        if lane == ENTRY:
            right = traffic[RIGHT - 1]
            clear = all(
                abs(dx) >= 10 and np.sign(dx) * (dx + 2.5 * (other_speed - v)) >= 10
                for seen, dx, other_speed in right if seen
            )
            if clear:
                lane = RIGHT
            else:
                _, offset, other_speed = min((c for c in right if c[0]), key=lambda c: abs(c[1]))
                speed = min(10, other_speed + 0.45 * (offset - 15), 0.5 * (remaining - 18))

        # Follow leaders in both lanes while the vehicle overlaps their footprints.
        for road, center in ((RIGHT, 0), (LEFT, 3.5)):
            if lane != road and abs(y - center) > 2.7:
                continue
            seen, dx, lead_speed = traffic[road - 1, 0]
            if seen:
                speed = min(speed, lead_speed + 0.5 * (dx - 7 - 0.7 * v))
        return lane, np.float32(max(0, speed))

    def acceleration(self):
        return (0.8 * (self.desired_speed - self.env.ego[3])).clamp(*ACC_LIMITS)
