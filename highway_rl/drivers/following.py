"""Measure clearance to a leader along the driver's route."""

from math import cos, hypot, sin

from shapely.geometry import LineString, Point

from highway_rl.simulation.dynamics import Vehicle
from highway_rl.simulation.observation import ObservedVehicle


def following_gap(route: LineString, vehicle: Vehicle, other: ObservedVehicle) -> tuple[float, float] | None:
    """Observed bumper gap and speed of a body aligned ahead on the own path."""
    progress = route.project(Point(vehicle.state.x, vehicle.state.y))
    other_progress = route.project(Point(other.position))
    bounds = vehicle.bounds
    path_strip = route.buffer((bounds[3] - bounds[1]) / 2, cap_style=2, join_style=2)
    before = route.interpolate(max(0, other_progress - 0.5))
    after = route.interpolate(min(route.length, other_progress + 0.5))
    dx, dy = after.x - before.x, after.y - before.y
    length = hypot(dx, dy)
    tx, ty = dx / length, dy / length
    if (
        other_progress <= progress
        or not path_strip.covers(other.centerline)
        or tx * cos(other.heading) + ty * sin(other.heading) <= 0
    ):
        return None
    rear_station = min(route.project(Point(xy)) for xy in other.footprint.exterior.coords)
    gap = rear_station - progress - bounds[2]
    speed = max(0.0, other.velocity[0] * tx + other.velocity[1] * ty)
    return gap, speed
