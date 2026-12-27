"""Bounded longitudinal control shared by hybrid and end-to-end policies."""

from math import log

from torch.nn.functional import softplus

from highway_rl.simulation.vehicle import ACC_LIMITS

LO, HI = ACC_LIMITS
MID, SCALE = (HI + LO) / 2, (HI - LO) / 2


def acceleration(z):
    return MID + SCALE * z.tanh()


def log_jacobian(z):
    return log(SCALE) + 2 * (log(2) - z - softplus(-2 * z))
