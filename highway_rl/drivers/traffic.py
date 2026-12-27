"""IDM following, merge responses, and pure-pursuit route tracking."""

from dataclasses import dataclass
from math import atan2, cos, hypot, sin, sqrt

from shapely.geometry import LineString, Point

from highway_rl.drivers.following import following_gap
from highway_rl.simulation.dynamics import Control, Vehicle
from highway_rl.simulation.observation import Observation, ObservedVehicle


@dataclass(frozen=True)
class DriverParameters:
    desired_speed: float = 13.0  # m/s
    time_headway: float = 1.2  # s
    minimum_gap: float = 2.0  # m
    acceleration: float = 2.0  # m/s², free-road acceleration scale
    braking: float = 3.0  # m/s², comfortable braking scale
    yielding: float = 0.0  # dimensionless preference for passing after
    go_first: float = 0.0  # dimensionless preference for passing before

    def gap_penalty(self, speed: float, leader_speed: float, gap: float) -> float:
        """IDM braking term, using bumper clearance and closing speed."""
        closing_term = speed * (speed - leader_speed) / (2 * sqrt(self.acceleration * self.braking))
        desired_gap = self.minimum_gap + max(0.0, speed * self.time_headway + closing_term)
        return (desired_gap / max(gap, 0.1)) ** 2


class TrafficDriver:
    def __init__(self, route: LineString, parameters: DriverParameters = DriverParameters()):
        self.route = route
        self.parameters = parameters
        first, last = route.coords[0], route.coords[-1]
        self.straight = len(route.coords) == 2 and first[1] == last[1] and first[0] < last[0]
        self.lane_y = first[1]

    def control(self, observation: Observation) -> Control:
        """Act on local observations, using only this driver's own planned route."""
        vehicle = observation.vehicle
        state = vehicle.state
        p = self.parameters
        free = p.acceleration * (1 - (state.vx / p.desired_speed) ** 4)
        requested = free
        limit = vehicle.parameters.acc_limits[1]
        for other in observation.neighbors:
            leader = self.following(vehicle, other)
            if leader is not None:
                gap, speed = leader
                limit = min(limit, free - p.acceleration * p.gap_penalty(state.vx, speed, gap))
            elif self.moving_in_alongside(vehicle, other):
                # A driver's personality stays fixed throughout the encounter.
                preference = p.go_first - p.yielding
                scale = p.acceleration if preference > 0 else p.braking
                requested = free + scale * preference / (1 + abs(preference))

        acceleration = max(vehicle.parameters.acc_limits[0], min(requested, limit))
        return Control(acceleration=acceleration, steering_rate=self._steering(vehicle))

    def following(self, vehicle: Vehicle, other: ObservedVehicle) -> tuple[float, float] | None:
        if not self.straight:
            return following_gap(self.route, vehicle, other)
        x, y = other.position
        if x <= vehicle.state.x:
            return None
        c, s = abs(cos(other.heading)), abs(sin(other.heading))
        half_width = (other.width * c + other.length * s) / 2
        if abs(y - self.lane_y) >= 1.75 + half_width:
            return None
        gap = x - (other.length * c + other.width * s) / 2 - vehicle.state.x - vehicle.bounds[2]
        return gap, other.velocity[0]

    def moving_in_alongside(self, vehicle: Vehicle, other: ObservedVehicle) -> bool:
        """Is the other car alongside us and moving toward our lane?"""
        x, y = other.position
        vx, vy = other.velocity
        state = vehicle.state
        c, s = cos(state.psi), sin(state.psi)
        dx, dy = x - state.x, y - state.y
        lateral = dy * c - dx * s
        if abs(lateral) > 3.5 or lateral * (vy * c - vx * s) >= 0:
            return False
        # Only react while the other car is still alongside our lane.
        if abs(lateral) <= vehicle.bounds[3] + other.width / 2:
            return False
        longitudinal = dx * c + dy * s
        angle = other.heading - state.psi
        half_length = (other.length * abs(cos(angle)) + other.width * abs(sin(angle))) / 2
        return vehicle.bounds[0] - half_length < longitudinal < vehicle.bounds[2] + half_length

    def _steering(self, vehicle: Vehicle) -> float:
        """Pure pursuit from the rear axle; the dynamics enforces actuator limits."""
        state = vehicle.state
        if self.straight and state.y == self.lane_y and state.psi == 0:
            return -4.0 * state.delta
        rear_x = state.x - vehicle.geometry.lr * cos(state.psi)
        rear_y = state.y - vehicle.geometry.lr * sin(state.psi)
        progress = self.route.project(Point(rear_x, rear_y))
        lookahead = max(6.0, 0.8 * state.vx)
        target = self.route.interpolate(progress + lookahead)
        dx, dy = target.x - rear_x, target.y - rear_y
        angle = atan2(dy, dx) - state.psi
        desired_angle = atan2(2 * vehicle.geometry.wheelbase * sin(angle), hypot(dx, dy))
        return 4.0 * (desired_angle - state.delta)
