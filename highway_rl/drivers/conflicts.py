"""Route-corridor conflicts and longitudinal travel-time calculations."""

from dataclasses import dataclass
from math import ceil, cos, inf, sin, sqrt

import numpy as np

from shapely import get_coordinates, get_parts
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import substring

from highway_rl.simulation.dynamics import Vehicle
from highway_rl.simulation.observation import ObservedVehicle


@dataclass(frozen=True)
class MotionPrediction:
    path: LineString
    speed: float
    half_length: float
    half_width: float

    @property
    def corridor(self) -> BaseGeometry:
        return self.path.buffer(self.half_width, cap_style=2, join_style=2)


def predict_motion(other: ObservedVehicle, horizon: float) -> MotionPrediction:
    """Continue measured speed and turn rate; use heading for a stationary body.

    Project the body dimensions onto the motion axes, so lateral drift is
    represented without reading the other vehicle's steering or route.
    """
    speed = other.speed
    if speed > 0:
        ux, uy = other.velocity[0] / speed, other.velocity[1] / speed
    else:
        ux, uy = cos(other.heading), sin(other.heading)
    c = abs(ux * cos(other.heading) + uy * sin(other.heading))
    s = abs(ux * sin(other.heading) - uy * cos(other.heading))
    half_length = (other.length * c + other.width * s) / 2
    half_width = (other.length * s + other.width * c) / 2
    x, y = other.position
    if speed == 0:
        points = [(x + half_length * ux, y + half_length * uy)]
    else:
        # Resolve turns in at most 0.1 rad increments; sinc also covers zero turn.
        times = np.linspace(0, horizon, max(2, ceil(abs(other.yaw_rate) * horizon / 0.1) + 1))
        angle = other.yaw_rate * times / 2
        factor = times * np.sinc(angle / np.pi)
        vx, vy = other.velocity
        points = list(zip(x + factor * (vx * np.cos(angle) - vy * np.sin(angle)),
                          y + factor * (vx * np.sin(angle) + vy * np.cos(angle))))
    path = LineString([(x - half_length * ux, y - half_length * uy), *points])
    return MotionPrediction(path, speed, half_length, half_width)


@dataclass(frozen=True)
class Conflict:
    """Body entry/clearance distances and their predicted overlap polygon."""

    entry: float
    exit: float
    other_entry: float
    other_exit: float
    region: BaseGeometry


def _local_regions(route: LineString, overlap: BaseGeometry, width: float):
    """Check overlap in body-width patches, allowing spatially separated occupancy."""
    for part in get_parts(overlap):
        if part.area == 0:
            continue
        stations = [route.project(Point(xy)) for xy in get_coordinates(part)]
        start, end = min(stations), max(stations)
        while start < end:
            stop = min(start + width, end)
            strip = substring(route, start, stop).buffer(width / 2, cap_style=2, join_style=2)
            for patch in get_parts(part.intersection(strip)):
                if patch.area > 0:
                    yield patch
            start = stop


def future_corridor(route: LineString, vehicle: Vehicle, horizon: float) -> BaseGeometry:
    """Own known path, bounded by travel under maximum acceleration over the horizon."""
    xmin, ymin, xmax, ymax = vehicle.geometry.outline_as_polygon.bounds
    station = route.project(Point(vehicle.state.x, vehicle.state.y))
    speed = vehicle.state.vx
    limit = vehicle.parameters.vx_limits[1]
    acceleration = vehicle.parameters.acc_limits[1]
    accelerating_time = min(horizon, (limit - speed) / acceleration)
    distance = (
        speed * accelerating_time + acceleration * accelerating_time ** 2 / 2
        + limit * (horizon - accelerating_time)
    )
    path = substring(route, max(0.0, station + xmin), min(route.length, station + distance + xmax))
    return path.buffer((ymax - ymin) / 2, cap_style=2, join_style=2)


def route_conflicts(
    route: LineString, vehicle: Vehicle, other: MotionPrediction, horizon: float, clearance: float,
) -> tuple[BaseGeometry, BaseGeometry, list[Conflict]]:
    """Intersect the own planned corridor with an observed neighbor's motion forecast."""
    xmin, ymin, xmax, ymax = vehicle.geometry.outline_as_polygon.bounds
    station = route.project(Point(vehicle.state.x, vehicle.state.y))
    own_corridor = future_corridor(route, vehicle, horizon)
    other_corridor = other.corridor
    overlap = own_corridor.intersection(other_corridor)
    conflicts = []
    for part in _local_regions(route, overlap, ymax - ymin):
        points = [Point(xy) for xy in get_coordinates(part)]
        stations = [route.project(point) for point in points]
        other_stations = [other.path.project(point) for point in points]
        conflict = Conflict(
            min(stations) - station - xmax - clearance / 2,
            max(stations) - station - xmin + clearance / 2,
            min(other_stations) - 2 * other.half_length - clearance / 2,
            max(other_stations) + clearance / 2,
            part,
        )
        if conflict.exit > 0 and conflict.other_exit > 0:
            conflicts.append(conflict)
    return own_corridor, other_corridor, conflicts


def arrival_time(distance: float, speed: float, acceleration: float = 0.0, speed_limit: float = inf) -> float:
    """First arrival under constant acceleration, stopping at zero or the speed limit."""
    if distance <= 0:
        return 0.0
    if acceleration == 0:
        return distance / speed if speed > 0 else inf
    if acceleration > 0:
        time_to_limit = (speed_limit - speed) / acceleration
        distance_to_limit = (speed + speed_limit) * time_to_limit / 2
        if distance >= distance_to_limit:
            return time_to_limit + (distance - distance_to_limit) / speed_limit
    discriminant = speed * speed + 2 * acceleration * distance
    if discriminant <= 0:
        return inf
    return 2 * distance / (speed + sqrt(discriminant))


def acceleration_to_reach(distance: float, speed: float, time: float, speed_limit: float) -> float:
    """Acceleration boundary for reaching a positive distance at a given time.

    Larger commands arrive earlier; smaller ones arrive later or stop short.
    For deadlines beyond the stopping time, return the stopping boundary.
    """
    if time == 0:
        return inf
    if time == inf or 2 * distance < speed * time:
        return -speed * speed / (2 * distance)
    acceleration = 2 * (distance - speed * time) / (time * time)
    if acceleration > 0 and speed + acceleration * time > speed_limit:
        if distance >= speed_limit * time:
            return inf
        return (speed_limit - speed) ** 2 / (2 * (speed_limit * time - distance))
    return acceleration
