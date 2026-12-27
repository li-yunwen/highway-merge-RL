"""Batched kinematic bicycle dynamics at the centre of gravity."""

import torch
from torch import where

from .vehicle import AXLE_DISTANCE, MAX_STEERING_ANGLE, VMAX, WHEELBASE


def integrate(state, a, rate):
    """Advance a batch of (x, y, heading, speed, steering) by 0.1 seconds."""
    x, y, psi, v0, d0 = state
    # The two 50 ms intervals also split at velocity and steering limits.
    mid = torch.full_like(x, 0.05)
    end = mid + mid
    tv = where(a == 0, end, (where(a > 0, torch.full_like(x, VMAX), 0.0) - v0) / a).clamp(0, 0.1)
    td = where(rate == 0, end, (rate.sign() * MAX_STEERING_ANGLE - d0) / rate).clamp(0, 0.1)
    lo, hi = torch.minimum(tv, td), torch.maximum(tv, td)
    cuts = (torch.minimum(lo, mid), mid.clamp(min=lo, max=hi), torch.maximum(hi, mid), end)

    def slope(angle, v, d):
        w = v * d.tan() / WHEELBASE
        c, s = angle.cos(), angle.sin()
        return v * c - AXLE_DISTANCE * w * s, v * s + AXLE_DISTANCE * w * c, w

    start = 0.0
    v, d = v0, d0
    for t in cuts:
        h = t - start
        vn = (v0 + a * t).clamp(0, VMAX)
        dn = (d0 + rate * t).clamp(-MAX_STEERING_ANGLE, MAX_STEERING_ANGLE)
        vm, dm = (v + vn) / 2, (d + dn) / 2
        x1, y1, w1 = slope(psi, v, d)
        x2, y2, w2 = slope(psi + h * w1 / 2, vm, dm)
        x3, y3, w3 = slope(psi + h * w2 / 2, vm, dm)
        x4, y4, w4 = slope(psi + h * w3, vn, dn)
        x = x + h / 6 * (x1 + 2 * (x2 + x3) + x4)
        y = y + h / 6 * (y1 + 2 * (y2 + y3) + y4)
        psi = psi + h / 6 * (w1 + 2 * (w2 + w3) + w4)
        start, v, d = t, vn, dn
    return x, y, psi, v, d
