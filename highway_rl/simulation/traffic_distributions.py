"""Traffic parameters shared by seeded NumPy roads and batched PyTorch training."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Uniform:
    # Store the original tensor multiplier. Subtracting rounded endpoints
    # would give a different float for ranges such as 0.65 to 1.35.
    low: float
    span: float

    def sample(self, rng, size=None):
        return rng.uniform(self.low, self.low + self.span, size)

    def scale(self, u, offset=0):
        """Transform an existing unit draw without advancing the tensor RNG."""
        return offset + self.low + self.span * u


RAMP_LENGTH = Uniform(50, span=100)
TRAFFIC_OFFSET = Uniform(100, span=500)
EGO_SPEED = Uniform(8, span=5)
BASE_SPACING = Uniform(22, span=43)
GAP_FACTOR = Uniform(0.65, span=0.7)

SLOW_PROBABILITY = 0.14
SLOW_SPEED = Uniform(6, span=3)
REGULAR_SPEED = Uniform(11, span=6)
INITIAL_SPEED_FACTOR = Uniform(0.85, span=0.2)
HEADWAY = Uniform(1, span=0.6)

BRAKE_PROBABILITY = 0.35
MIN_BRAKE_DELAY = 3
BRAKE_DURATION = Uniform(0.6, span=1.4)
BRAKE_DECELERATION = Uniform(1.5, span=3)
NO_BRAKE_DELAY = 1e6

TRAFFIC_END_OFFSET = 107
QUEUE_BUFFER = 60
INFLOW_X = -80.0


def brake_horizon(traffic_end, ceil):
    """Latest braking onset, independent of the 20 s episode limit."""
    return (ceil(traffic_end / 6) + 15) * 0.55
