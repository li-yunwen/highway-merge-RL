"""Local vehicle observations, without other drivers' plans or actuator states."""

from dataclasses import dataclass
from math import cos, hypot, sin

from shapely.geometry import LineString, Polygon

from highway_rl.simulation.dynamics import Vehicle


@dataclass(frozen=True)
class ObservedVehicle:
    identifier: int
    position: tuple[float, float]  # body center, world coordinates (m)
    velocity: tuple[float, float]  # world velocity (m/s)
    heading: float  # rad
    length: float  # m
    width: float  # m
    yaw_rate: float = 0.0  # rad/s, measured heading change

    @property
    def speed(self) -> float:
        return hypot(*self.velocity)

    @property
    def centerline(self) -> LineString:
        x, y = self.position
        dx, dy = self.length / 2 * cos(self.heading), self.length / 2 * sin(self.heading)
        return LineString([(x - dx, y - dy), (x + dx, y + dy)])

    @property
    def footprint(self) -> Polygon:
        x, y = self.position
        c, s = cos(self.heading), sin(self.heading)
        return Polygon([
            (x + c * dx - s * dy, y + s * dx + c * dy)
            for dx, dy in ((-self.length / 2, -self.width / 2), (self.length / 2, -self.width / 2),
                           (self.length / 2, self.width / 2), (-self.length / 2, self.width / 2))
        ])


@dataclass(frozen=True)
class Observation:
    identifier: int
    vehicle: Vehicle  # own state, dimensions, and physical limits
    neighbors: tuple[ObservedVehicle, ...]
    radius: float  # circular observation window (m)
