"""Vehicle footprints, collisions and road boundaries."""

from math import radians

import torch

from .vehicle import FRONT, REAR, WIDTH

LENGTH = FRONT - REAR
HALF = LENGTH / 2
OFFSET = (FRONT + REAR) / 2


def vehicle_overlap_mask(dx, dy, cos_psi, sin_psi):
    """Test four separating axes using centre offsets in NumPy or PyTorch."""
    ax = HALF * (1 + abs(cos_psi)) + WIDTH * abs(sin_psi)
    ay = WIDTH * (1 + abs(cos_psi)) + HALF * abs(sin_psi)
    return (
        (abs(dx) <= ax)
        & (abs(dy) <= ay)
        & (abs(dx * cos_psi + dy * sin_psi) <= ax)
        & (abs(dy * cos_psi - dx * sin_psi) <= ay)
    )


def contact_details(state, tx, ty, active):
    """Return Ego hits by vehicle, traffic collisions by road, and longitudinal offsets."""
    x, y, psi, _, _ = state
    c, s = psi[:, None, None].cos(), psi[:, None, None].sin()
    dx = tx + OFFSET - x[:, None, None] - OFFSET * c
    dy = ty - y[:, None, None] - OFFSET * s
    hits = vehicle_overlap_mask(dx, dy, c, s) & active
    neighbors = (tx[:, :, :-1] - tx[:, :, 1:] <= LENGTH) & active[:, :, 1:]
    return hits, neighbors.any((1, 2)), dx


def contact(state, tx, ty, active):
    hits, other, _ = contact_details(state, tx, ty, active)
    return hits.any((1, 2)) | other


def boundaries(state, entry, corners):
    """Check road containment and full entry into the right lane."""
    x, y, psi, _, _ = state
    c, s = psi.cos()[:, None], psi.sin()[:, None]
    u, v = corners
    px = x[:, None] + u * c - v * s
    py = y[:, None] + u * s + v * c
    main = (py >= -1.75) & (py <= 5.25)
    ramp = (px >= -10) & (py >= -5.25) & (py <= -1.75) & (py >= -1.75 + 0.175 * (px - entry[:, None]))
    across = (((entry - x) * c[:, 0] - (1.75 + y) * s[:, 0] - OFFSET).abs() < HALF) & (
        ((entry - x) * s[:, 0] + (1.75 + y) * c[:, 0]).abs() < WIDTH
    )
    merged = (py.abs() <= 1.75).all(1) & (psi.abs() < radians(5))
    return ~(main | ramp).all(1) | across, merged
