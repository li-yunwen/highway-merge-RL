"""Batched reference paths for the lower entrance and right main lane."""

import torch

from highway_rl.simulation import ENTRY, RIGHT


class CubicPath:
    """Start on the ramp and install one fixed cubic per committed vehicle."""

    def __init__(self, n, *, device, dtype):
        self.u = torch.linspace(0, 1, 31, device=device, dtype=dtype)[None, :]
        self.curve = self.u.square() * (3 - 2 * self.u)
        self.points = torch.zeros(n, 2, 34, device=device, dtype=dtype)
        self.lane = torch.zeros(n, device=device, dtype=torch.long)

    def reset(self, mask, entry):
        """The straight ramp reference ends where the taper starts."""
        self.lane.masked_fill_(mask, ENTRY)
        self.points[:, 0, 0].masked_fill_(mask, -10.0)
        self.points[:, 1].masked_fill_(mask[:, None], -3.5)
        end = self.points[:, 0, 1:]
        end.copy_(torch.where(mask[:, None], (entry - 20)[:, None], end))

    def commit(self, ego, requested, *, rule=False):
        """Later gap selections leave the lateral reference unchanged."""
        change = requested & (self.lane == ENTRY)
        x, _, _, speed, _ = ego
        # Preserve the two policies' original lengths and floating-point arithmetic.
        if rule:
            length = (2.5 * speed).clamp_min(20)
            y = -3.5 + 3.5 * self.curve
        else:
            length = (3 * speed).clamp_min(18)
            y = 3.5 * (self.curve - 1)
        xx = x[:, None] + length[:, None] * self.u
        xs, ys = self.points[:, :, 1:32].unbind(1)
        xs.copy_(torch.where(change[:, None], xx, xs))
        ys.copy_(torch.where(change[:, None], y, ys))
        self.points[:, 0, 32:].masked_fill_(change[:, None], 4000.0)
        self.points[:, 1, 32:].masked_fill_(change[:, None], 0.0)
        self.lane.masked_fill_(change, RIGHT)
        return change
